#!/usr/bin/env python3
"""Track a four-point chord calibration on a webcam or video."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from chord_overlay import C_MAJOR, FRET_POSITIONS, TOUCH_HIDDEN, draw_overlay
from chord_shapes import print_dataset_chords, resolve_chord


CORNER_NAMES = ("Nut S6", "Nut S1", "Fret 4 S6", "Fret 4 S1")
UNIT_CORNERS = np.float32(((0, 0), (0, 1), (1, 0), (1, 1)))
FRET_DISTANCE = np.r_[0.0, (1 - 2 ** (-np.arange(1.0, 16.0) / 12)) / FRET_POSITIONS[-1]]
LOCKED = "Kalibrasi aktif | C: ulangi"
LOST = "Pelacakan hilang | C: kalibrasi"


def project(points, matrix):
    values = np.asarray(points, dtype=np.float32)
    return cv2.perspectiveTransform(values.reshape(1, -1, 2), matrix).reshape(values.shape)


def calibration_transform(corners, shape):
    corners = np.asarray(corners, dtype=np.float32)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError("Empat titik kalibrasi diperlukan")
    if np.any(corners < 0) or np.any(corners >= (shape[1], shape[0])):
        raise ValueError("Titik kalibrasi harus berada di dalam frame")
    outline = corners[[0, 1, 3, 2]]
    nut, fret4 = corners[:2], corners[2:]
    if (not cv2.isContourConvex(outline) or cv2.contourArea(outline) < 180
            or np.linalg.norm(nut[1] - nut[0]) < 10
            or np.linalg.norm(fret4[1] - fret4[0]) < 10):
        raise ValueError("Pilih nut dan fret 4, masing-masing dari S6 ke S1")
    return cv2.getPerspectiveTransform(UNIT_CORNERS, corners)


def calibrated_marks(transform, fingering=C_MAJOR):
    strings = [(6 - string) / 5 for string, _, _ in fingering]
    chord = [(FRET_DISTANCE[fret - 1] + 0.76 * (FRET_DISTANCE[fret] - FRET_DISTANCE[fret - 1]), y)
             for y, (_, fret, _) in zip(strings, fingering)]
    return project(chord, transform)


class FretTouchDetector:
    """Infer fret contact from visible changes against an uncovered fretboard."""

    _BOARD_QUAD = np.float32(((0.04, 0.04), (1.02, 0.04), (1.02, 0.96), (0.04, 0.96)))
    _BOARD_DST = np.float32(((0, 0), (95, 0), (95, 47), (0, 47)))
    _DOT_DST = np.float32(((0, 0), (15, 0), (15, 11), (0, 11)))

    _NEIGHBORHOOD = np.ones((3, 3), dtype=np.uint8)

    def __init__(self, enter_frames=1, exit_frames=3):
        self.enter_frames = enter_frames
        self.exit_frames = exit_frames
        self.touching = False
        self._enter_streak = 0
        self._exit_streak = 0
        self._open_board = None
        self._clear_grids = []
        self._open_dots = {}

    def mark_lost(self):
        # Missing video evidence can neither confirm contact nor confirm release.
        self._enter_streak = 0
        self._exit_streak = 0

    @staticmethod
    def _sample(frame, src, dst, size):
        matrix = cv2.getPerspectiveTransform(src, dst)
        patch = cv2.warpPerspective(frame, matrix, size)
        return cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)

    @staticmethod
    def _visible_change(current, reference, light_shift):
        delta = current - reference
        delta[..., 0] -= light_shift
        return np.linalg.norm(delta, axis=2) > 22.0

    @classmethod
    def _local_change(cls, current, reference, visible):
        # Allow a one-pixel registration error on the rectified fretboard.
        # A shifted string or fret wire should not look like a new fingertip.
        chroma = current[..., 1:]
        window = reference[..., 1:].copy()
        below = cv2.erode(window, cls._NEIGHBORHOOD) - chroma
        above = chroma - cv2.dilate(window, cls._NEIGHBORHOOD)
        difference = np.maximum(0.0, np.maximum(below, above))
        direct_chroma = np.linalg.norm(chroma - window, axis=2)
        mask = (visible & (direct_chroma > 16.5)
                & (np.linalg.norm(difference, axis=2) > 10.0)).astype(np.uint8)
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, cls._NEIGHBORHOOD)

    @staticmethod
    def _compact_change(mask, min_area):
        if not mask.size or np.count_nonzero(mask) < min_area:
            return False
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        return any(width >= 4 and height >= 4 and area >= min_area
                   for _, _, width, height, area in stats[1:])

    @staticmethod
    def _target_patch(mask, x, y):
        return mask[max(0, y - 6):min(48, y + 7), max(0, x - 8):min(96, x + 9)]

    def update(self, frame, corners, fingering=C_MAJOR):
        if corners is None:
            self.mark_lost()
            return self.touching
        corners = np.asarray(corners, dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(UNIT_CORNERS, corners)
        board = self._sample(frame, project(self._BOARD_QUAD, matrix), self._BOARD_DST, (96, 48))
        if self._open_board is None:
            self._open_board = board.copy()
            self._clear_grids.append(corners.copy())
        spacing = np.linalg.norm(corners[1::2] - corners[::2], axis=1).min() / 5
        shift = np.linalg.norm(corners - self._clear_grids[-1], axis=1).max()
        aligned = shift <= max(1.5, 0.10 * spacing)
        light = float(np.clip(np.median(board[..., 0] - self._open_board[..., 0]), -18.0, 18.0))
        visible = self._visible_change(board, self._open_board, light)
        area = np.mean(visible)
        local = self._local_change(board, self._open_board, visible)
        chroma_change = np.linalg.norm(board[..., 1:] - self._open_board[..., 1:], axis=2)
        # Changes at the nut edge are often caused by small tracking shifts.
        # The first playable position is further into the board.
        local[:, :8] = 0
        contact = self._compact_change(local, min_area=32) or (
            aligned and area >= 0.32 and np.mean(visible & (chroma_change > 15.0)) >= 0.035)
        targets = []
        for string, fret, _ in fingering:
            u = FRET_DISTANCE[fret - 1] + 0.76 * (FRET_DISTANCE[fret] - FRET_DISTANCE[fret - 1])
            v = (6 - string) / 5.0
            if fret <= 4:
                x = round((u - 0.04) * 95 / 0.98)
                y = round((v - 0.04) * 47 / 0.92)
                targets.append((x, y))
                patch = self._target_patch(local, x, y)
            else:
                top, bottom = max(0.0, v - 0.11), min(1.0, v + 0.11)
                quad = project(((u - 0.07, top), (u + 0.07, top),
                                (u + 0.07, bottom), (u - 0.07, bottom)), matrix)
                if not np.isfinite(quad).all() or np.any(quad < 0) or np.any(quad >= frame.shape[1::-1]):
                    continue
                current = self._sample(frame, quad, self._DOT_DST, (16, 12))
                key = string, fret
                if key not in self._open_dots and not self.touching and not contact:
                    self._open_dots[key] = current
                reference = self._open_dots.get(key)
                if reference is None:
                    continue
                valid = self._visible_change(current, reference, light)
                patch = self._local_change(current, reference, valid)
            if self._compact_change(patch, min_area=14):
                contact = True
        if not contact and targets and shift <= max(1.5, 0.70 * spacing):
            stable_change = visible
            if not aligned:
                stable_change = None
                # Try recent clean grids when the tracker slips as a finger enters,
                # including when the guitar has just moved back to an earlier pose.
                for grid in reversed(self._clear_grids):
                    if np.linalg.norm(corners - grid, axis=1).max() > max(1.5, 0.70 * spacing):
                        continue
                    reference = cv2.getPerspectiveTransform(UNIT_CORNERS, grid)
                    stable = self._sample(frame, project(self._BOARD_QUAD, reference), self._BOARD_DST, (96, 48))
                    stable_light = float(np.clip(np.median(stable[..., 0] - self._open_board[..., 0]), -18.0, 18.0))
                    change = self._visible_change(stable, self._open_board, stable_light)
                    if stable_change is None or np.count_nonzero(change) < np.count_nonzero(stable_change):
                        stable_change = change
            # A local silhouette is useful only when the rest of the board matches.
            if stable_change is not None and np.mean(stable_change) < 0.12:
                stable_change = cv2.morphologyEx(stable_change.astype(np.uint8),
                                                 cv2.MORPH_OPEN, self._NEIGHBORHOOD)
                stable_change[:, :8] = 0
                contact = any(self._compact_change(self._target_patch(stable_change, x, y), min_area=20)
                              for x, y in targets)
        if not contact and self.touching and not aligned and area >= 0.32:
            self.mark_lost()
            return True
        if contact:
            self._enter_streak += 1
            self._exit_streak = 0
            if self._enter_streak >= self.enter_frames:
                self.touching = True
        else:
            self._enter_streak = 0
            self._exit_streak += 1
            if self._exit_streak >= self.exit_frames:
                self.touching = False
            if not self.touching and area < 0.12:
                # Don't learn a small, partially visible finger as the board.
                safe = ~cv2.dilate(visible.astype(np.uint8), self._NEIGHBORHOOD).astype(bool)
                self._open_board[safe] = 0.90 * self._open_board[safe] + 0.10 * board[safe]
                if aligned:
                    self._clear_grids[-1] = corners.copy()
                else:
                    self._clear_grids = [self._clear_grids[-1], corners.copy()]
        return self.touching


class CalibratedOverlay:
    def __init__(self, frame, corners, *, fingering=C_MAJOR):
        self.gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        matrix = calibration_transform(corners, frame.shape)
        self.corners = np.asarray(corners, dtype=np.float32)
        self.last_corners = self.corners
        self.fingering = fingering
        self.marks = calibrated_marks(matrix, fingering)
        nut, fret4 = self.corners[:2].mean(axis=0), self.corners[2:].mean(axis=0)
        self.axis = fret4 - nut
        self.length = np.linalg.norm(self.axis)
        self.axis /= self.length
        self.features = self.reference_features(matrix)
        self.transform = None

    def reference_features(self, matrix):
        # Anchor to the headstock and the neck beyond fret 4. The playing hand
        # frequently crosses the first three fret spaces.
        sections = ((-0.90, 0.06, 64), (1.02, 2.25, 96))
        features = []
        for start, end, limit in sections:
            surface = [(start, 0.01), (end, 0.01), (end, 0.99), (start, 0.99)]
            region = project(surface, matrix)
            if not np.isfinite(region).all() or np.max(np.abs(region)) >= max(self.gray.shape) * 4:
                raise ValueError("Sudut fretboard terlalu tajam untuk kalibrasi")
            mask = np.zeros_like(self.gray)
            cv2.fillConvexPoly(mask, np.rint(region).astype(np.int32), 255)
            group = cv2.goodFeaturesToTrack(
                self.gray, maxCorners=limit, qualityLevel=0.007, minDistance=3,
                mask=mask, blockSize=3,
            )
            if group is not None:
                features.append(group)
        if not features:
            raise ValueError("Detail fretboard terlalu sedikit. Dekatkan gitar atau tambah cahaya")
        result = np.concatenate(features)
        if len(result) < 10 or np.ptp(result[:, 0] @ self.axis) < 0.80 * self.length:
            raise ValueError("Detail fretboard terlalu sedikit. Dekatkan gitar atau tambah cahaya")
        return result

    def update(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.shape != self.gray.shape:
            return None, LOST
        predicted = self.features.copy()
        if self.transform is not None:
            predicted = cv2.transform(self.features, self.transform)
        options = {"winSize": (19, 19), "maxLevel": 3, "flags": cv2.OPTFLOW_USE_INITIAL_FLOW}
        forward, status, error = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.features, predicted, **options)
        valid = status.ravel().astype(bool) & (error.ravel() < 19)
        if valid.sum() < 8:
            return None, LOST
        source = self.features[valid]
        target = forward[valid]
        backward, status, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, target, source.copy(), **options)
        valid = status.ravel().astype(bool) & (np.linalg.norm(backward - source, axis=2).ravel() < 1.6)
        if valid.sum() < 8:
            return None, LOST
        source, target = source[valid, 0], target[valid, 0]
        matrix, inliers = cv2.estimateAffinePartial2D(
            source, target, method=cv2.RANSAC, ransacReprojThreshold=1.65,
            maxIters=500, confidence=0.98, refineIters=10,
        )
        if matrix is None:
            return None, LOST
        inliers = inliers.ravel().astype(bool)
        if (inliers.sum() < 8 or inliers.mean() < 0.63
                or np.ptp(source[inliers] @ self.axis) < 0.80 * self.length):
            return None, LOST
        scale = np.linalg.norm(matrix[0, :2])
        if not 0.65 <= scale <= 1.55 or matrix[0, 0] < 0.80 * scale:
            return None, LOST
        transformed = cv2.transform(self.corners[None], matrix)[0]
        if np.any(transformed < 0) or np.any(transformed >= (frame.shape[1], frame.shape[0])):
            return None, LOST
        self.transform = matrix
        self.last_corners = transformed
        return cv2.transform(self.marks[None], matrix)[0], LOCKED


def select_corners(window, frame):
    corners = []

    def pointer(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and len(corners) < 4:
            corners.append((x, y))

    cv2.setMouseCallback(window, pointer)
    try:
        while True:
            preview = frame.copy()
            for index, (x, y) in enumerate(corners):
                cv2.circle(preview, (x, y), 4, (104, 240, 110), -1)
                cv2.putText(preview, str(index + 1), (x + 4, y - 5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (104, 240, 110), 1, cv2.LINE_AA)
            prompt = f"Klik {CORNER_NAMES[len(corners)]}" if len(corners) < 4 else "Enter: pakai empat titik"
            draw_overlay(cv2, preview, None, f"{prompt} | R: ulangi | Esc: batal", hud_bottom=True)
            cv2.imshow(window, preview)
            key = cv2.waitKey(20) & 0xFF
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key == ord("r"):
                corners.clear()
            if key in (10, 13) and len(corners) == 4:
                return corners
    finally:
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1:
            cv2.setMouseCallback(window, lambda *args: None)


def process(source, *, output=None, seed=None, headless=False, chord_name="C", hide_on_touch=True):
    from playing_area import PlayingAreaGuard
    from fret_geometry import inspect_targets, measured_wires
    from auto_chord_overlay import load_detector, default_model_path
    chord = resolve_chord(chord_name)
    window = f"GuitarVision {chord.label}"
    video = cv2.VideoCapture(source)
    writer = None
    tracker = None
    detector = None
    touch_detector = PlayingAreaGuard() if hide_on_touch else None
    frame_number = 0
    counts = Counter()
    note = ""
    started = perf_counter()
    try:
        if not video.isOpened():
            raise RuntimeError(f"Tidak bisa membuka {source}")
        fps = video.get(cv2.CAP_PROP_FPS)
        fps = fps if np.isfinite(fps) and fps > 0 else 30
        if not headless:
            cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if seed is not None and frame_number == seed["frame_index"]:
                tracker = CalibratedOverlay(frame, seed["corners"], fingering=chord.fingering)
            if tracker is None:
                positions, status = None, note or "C: pilih 4 titik nut dan fret 4"
            else:
                positions, status = tracker.update(frame)
            corners = tracker.last_corners if positions is not None else None
            now = perf_counter() if isinstance(source, int) else frame_number / fps
            if touch_detector is not None and touch_detector.update(frame, corners, chord.fingering, now):
                positions, status = None, TOUCH_HIDDEN
            elif corners is not None:
                lines = ([], [])
                if max(f for _,f,_ in chord.fingering) > 4:
                    if detector is None:
                        detector = load_detector(default_model_path())
                    lines = detector(frame)
                positions, issue = inspect_targets(frame, corners, measured_wires(corners, *lines, manual=True),
                                                   chord.fingering)
                status = issue or LOCKED
            frame_number += 1
            counts["overlay" if positions is not None else "hidden"] += 1
            if not headless or output is not None:
                preview = frame.copy()
                draw_overlay(cv2, preview, positions, status, hud_bottom=True,
                             chord_name=chord.label, fingering=chord.fingering, barre=chord.barre)
            if output is not None:
                if writer is None:
                    size = (frame.shape[1], frame.shape[0])
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                    if not writer.isOpened():
                        raise RuntimeError(f"Tidak bisa menyimpan {output}")
                writer.write(preview)
            if headless:
                continue
            cv2.imshow(window, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("c"):
                corners = select_corners(window, frame)
                if corners is not None:
                    try:
                        tracker = CalibratedOverlay(frame, corners, fingering=chord.fingering)
                        if touch_detector is not None:
                            touch_detector.reset()
                        note = ""
                    except ValueError as error:
                        tracker = None
                        note = str(error)
        if frame_number == 0 or (seed is not None and frame_number <= seed["frame_index"] and headless):
            raise RuntimeError("Frame kalibrasi tidak tersedia")
    finally:
        video.release()
        if writer is not None:
            writer.release()
        if not headless:
            cv2.destroyAllWindows()
    print(f"{frame_number} frame | {frame_number / (perf_counter() - started):.1f} FPS | {dict(counts)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="Indeks webcam atau file video")
    parser.add_argument("--calibration", type=Path, help="JSON frame_index dan empat corners")
    parser.add_argument("--output", type=Path, help="Simpan overlay sebagai MP4")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--chord", default="C", help="Chord atau alias (mis. C, Am, D7, Asus4, Bb)")
    parser.add_argument("--list-chords", action="store_true", help="Daftar chord dari dataset data teman")
    args = parser.parse_args()
    if args.list_chords:
        print_dataset_chords()
        return
    try:
        resolve_chord(args.chord)
    except KeyError as error:
        parser.error(str(error))
    camera = args.source.isdecimal()
    if args.headless and (not args.output or not args.calibration):
        parser.error("--headless memerlukan --calibration dan --output")
    if args.calibration and camera:
        parser.error("Gunakan C di jendela webcam untuk mengkalibrasi kamera")
    if not camera and not Path(args.source).is_file():
        parser.error("File video tidak ditemukan")
    if args.output:
        if args.output.suffix.lower() != ".mp4" or args.output.exists():
            parser.error("Gunakan nama file .mp4 baru untuk --output")
        args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        seed = json.loads(args.calibration.read_text()) if args.calibration else None
        if args.calibration and (not isinstance(seed, dict) or type(seed.get("frame_index")) is not int
                                 or seed["frame_index"] < 0 or "corners" not in seed):
            parser.error("Kalibrasi perlu frame_index berbasis 0 dan corners")
        process(int(args.source) if camera else args.source,
                output=args.output, seed=seed, headless=args.headless,
                chord_name=args.chord, hide_on_touch=True)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
