#!/usr/bin/env python3
"""Draw one C-major guitar fingering on an image, video, or webcam feed."""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

from chord_shapes import FINGER_COLORS, print_dataset_chords, resolve_chord

TOUCH_HIDDEN = "Jari menyentuh fret - overlay disembunyikan"


# Each row is (physical string, fret, left-hand finger).
C_MAJOR = ((5, 3, 3), (4, 2, 2), (2, 1, 1))
FRET_POSITIONS = 1 - 2 ** (-np.arange(1.0, 5.0) / 12)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class FretLine:
    points: np.ndarray
    score: float

    @property
    def center(self):
        return self.points.mean(axis=0)

    @property
    def across(self):
        return self.points[-1] - self.points[0]

    @property
    def width(self):
        return float(np.linalg.norm(self.across))


def read_lines(result, nut_confidence, fret_confidence, point_confidence):
    if result.boxes is None or not len(result.boxes):
        return [], []
    if result.keypoints is None or tuple(result.keypoints.data.shape[1:]) != (6, 3):
        raise ValueError("Expected six S6-to-S1 keypoints on each fret and nut detection")
    result = result.cpu().numpy()
    nuts, frets = [], []
    for class_id, score, six in zip(result.boxes.cls, result.boxes.conf, result.keypoints.data):
        kind = result.names[int(class_id)]
        minimum = nut_confidence if kind == "nut" else fret_confidence
        if score < minimum or not np.isfinite(six).all() or np.min(six[:, 2]) < point_confidence:
            continue
        line = FretLine(six[:, :2].astype(np.float64), float(score))
        if line.width < 8:
            continue
        order = (line.points - line.points[0]) @ line.across / line.width**2
        if np.min(np.diff(order)) < 0.035:
            continue
        if kind == "nut":
            nuts.append(line)
        elif kind == "fret":
            frets.append(line)
    return nuts, frets


def ordered_frets(nut, frets):
    unit_across = nut.across / nut.width
    normal = np.array((unit_across[1], -unit_across[0]))
    suitable = [fret for fret in frets
                if 0.45 * nut.width <= fret.width <= 2.5 * nut.width
                and (fret.across / fret.width) @ unit_across >= 0.75]
    sides = [[], []]
    for fret in suitable:
        offset = fret.center - nut.center
        along = offset @ normal
        if abs(along) > max(3.0, 0.12 * nut.width):
            sides[int(along > 0)].append((fret, offset))
    if min(map(len, sides)) >= 4:
        return []
    side = max(sides, key=len)
    if len(side) < 4:
        return []

    axis = np.median([offset for _, offset in side], axis=0)
    axis /= np.linalg.norm(axis)
    perpendicular = np.array((-axis[1], axis[0]))
    candidates = []
    for fret, offset in side:
        distance = float(offset @ axis)
        if distance > 0 and abs(offset @ perpendicular) < 0.45 * nut.width + 0.1 * distance:
            candidates.append((distance, fret))
    candidates.sort(key=lambda pair: pair[0])

    distinct = []
    for distance, fret in candidates:
        if distinct and distance - distinct[-1][0] < max(2.0, 0.10 * nut.width):
            if fret.score > distinct[-1][1].score:
                distinct[-1] = (distance, fret)
        else:
            distinct.append((distance, fret))
    return [fret for _, fret in distinct[:4]]


def has_consistent_spacing(nut, frets):
    if len(frets) != 4:
        return False
    observed = np.array([fret.points for fret in frets]) - nut.points
    rails = observed[-1]
    rail_lengths = np.linalg.norm(rails, axis=1)
    if np.min(rail_lengths) < max(18.0, 0.65 * nut.width):
        return False
    along = np.einsum("fsc,sc->fs", observed, rails) / rail_lengths**2
    gaps = np.diff(np.vstack((np.zeros(6), along)), axis=0)
    if np.min(gaps * rail_lengths) < max(3.0, 0.10 * nut.width):
        return False
    deviation = np.linalg.norm(observed - along[..., None] * rails, axis=2)
    if np.quantile(deviation, 0.90) > max(2.0, 0.10 * nut.width):
        return False

    # A straight string under perspective follows u(t) = a*t / (1 + b*t).
    # Fit t/u using frets 1 and 4, then check the independent wires 2 and 3.
    first, *middle, last = FRET_POSITIONS
    fractions = (np.asarray(middle) - first) / (last - first)
    slopes = (1 - fractions[:, None]) * (first / along[0]) + fractions[:, None] * last
    expected = np.asarray(middle)[:, None] / slopes
    spacing_error = np.abs(along[1:3] - expected) / np.median(gaps, axis=0)
    return bool(np.quantile(spacing_error, 0.85) <= 0.24)


def _solve_lines(nuts, frets):
    if not nuts:
        return None, None, "Nut tidak terdeteksi"
    solutions = []
    for nut in sorted(nuts, key=lambda item: item.score, reverse=True):
        ordered = ordered_frets(nut, frets)
        if has_consistent_spacing(nut, ordered):
            solutions.append((nut, [nut, *ordered]))
    if not solutions:
        return None, None, "Arahkan kamera ke nut dan fret 1-4"
    nut, lines = solutions[0]
    if any(np.linalg.norm(other.center - nut.center) > 0.20 * nut.width for other, _ in solutions[1:]):
        return None, None, "Posisi nut ambigu"
    corners = np.float32([lines[0].points[0], lines[0].points[-1], lines[4].points[0], lines[4].points[-1]])
    return lines, corners, None


def _positions_from_lines(lines, corners, fingering):
    if max((fret for _, fret, _ in fingering), default=0) > 4:
        import cv2
        from calibrated_overlay import UNIT_CORNERS, calibrated_marks

        matrix = cv2.getPerspectiveTransform(UNIT_CORNERS, corners)
        return calibrated_marks(matrix, fingering), f"{len(fingering)} posisi chord terdeteksi"
    markers = []
    for string, fret, _ in fingering:
        column = 6 - string
        start, stop = lines[fret - 1].points[column], lines[fret].points[column]
        markers.append(start + 0.76 * (stop - start))
    return np.array(markers), f"{len(fingering)} posisi chord terdeteksi"


def chord_positions(nuts, frets, fingering=C_MAJOR):
    lines, corners, error = _solve_lines(nuts, frets)
    if error is not None:
        return None, error
    return _positions_from_lines(lines, corners, fingering)


def smooth_positions(previous, current, frame_width):
    if previous is None or current is None:
        return current
    if np.max(np.linalg.norm(current - previous, axis=1)) > max(12.0, frame_width * 0.035):
        return current
    return 0.35 * previous + 0.65 * current


def marker_color(finger):
    hex_color = FINGER_COLORS[finger].lstrip("#")
    return tuple(int(hex_color[i:i + 2], 16) for i in (4, 2, 0))


def draw_string_circle(cv2, frame, point, radius, color, number):
    x, y = point
    height, width = frame.shape[:2]
    margin = radius + 3
    left, top = max(0, x - margin), max(0, y - margin)
    right, bottom = min(width, x + margin + 1), min(height, y + margin + 1)
    if left >= right or top >= bottom:
        return
    patch = frame[top:bottom, left:right]
    fill = patch.copy()
    center = (x - left, y - top)
    dark = (20, 17, 15)
    cv2.circle(fill, center, radius, color, -1, cv2.LINE_AA)
    cv2.addWeighted(fill, 0.63, patch, 0.37, 0, dst=patch)
    cv2.circle(patch, center, radius, dark, 2, cv2.LINE_AA)
    cv2.circle(patch, center, radius, color, 1, cv2.LINE_AA)
    scale = min(0.68, radius * 0.074)
    label = str(number)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(label, font, scale, 1)
    anchor = (center[0] - tw // 2, center[1] + th // 2)
    cv2.putText(patch, label, anchor, font, scale, dark, 2, cv2.LINE_AA)
    cv2.putText(patch, label, anchor, font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_markers(cv2, frame, positions, fingering=C_MAJOR, *, barre=None):
    if positions is None:
        return
    height, width = frame.shape[:2]
    pixels = np.rint(positions).astype(int)
    labels = []
    barred = {}
    for xy, (string, fret, finger) in zip(pixels, fingering):
        if barre and finger == 1 and barre[1] <= string <= barre[0]:
            barred[string] = xy
        else:
            labels.append((xy, str(string), marker_color(finger)))
    if barred:
        start, end = barred[max(barred)], barred[min(barred)]
        color = marker_color(1)
        cv2.line(frame, tuple(start), tuple(end), (21, 21, 21), 5, cv2.LINE_AA)
        cv2.line(frame, tuple(start), tuple(end), color, 3, cv2.LINE_AA)
        labels.append(((start + end) // 2, f"{max(barred)}-{min(barred)}", color))
    if not labels:
        return
    # Keep the string anchors exact. A separate column keeps even adjacent
    # strings readable at webcam resolution and avoids crossing leader lines.
    labels.sort(key=lambda item: (item[0][1], item[0][0]))
    left, right = min(p[0] for p, _, _ in labels), max(p[0] for p, _, _ in labels)
    outbound = width - right >= left
    edge = int(np.clip(right + 23 if outbound else left - 23, 55 if not outbound else 1,
                       max(56, width - (55 if outbound else 1))))
    row_h = 26
    center = np.mean([p[1] for p, _, _ in labels])
    top = int(np.clip(center - row_h * (len(labels)-1)/2, 13, max(13, height-14-row_h*(len(labels)-1))))
    for i, (xy, label, color) in enumerate(labels):
        y = top + i * row_h
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .60, 2)
        x = edge + 4 if outbound else edge - tw - 4
        cv2.line(frame, tuple(xy), (edge, y), (22, 22, 22), 3, cv2.LINE_AA)
        cv2.line(frame, tuple(xy), (edge, y), color, 1, cv2.LINE_AA)
        cv2.rectangle(frame, (x-3, y-11), (x+tw+3, y+11), (26, 25, 24), -1)
        cv2.putText(frame, label, (x, y+th//2), cv2.FONT_HERSHEY_SIMPLEX, .60, (255,255,255), 2, cv2.LINE_AA)
    for xy, _, color in labels:
        cv2.circle(frame, tuple(xy), 4, (20,20,20), -1, cv2.LINE_AA)
        cv2.circle(frame, tuple(xy), 2, color, -1, cv2.LINE_AA)


def draw_overlay(cv2, frame, positions, status, *, hud_bottom=False,
                 chord_name="C mayor", fingering=C_MAJOR, barre=None):
    if status == TOUCH_HIDDEN:
        return
    height, width = frame.shape[:2]
    draw_markers(cv2, frame, positions, fingering, barre=barre)
    y = max(0, height - 63) if hud_bottom else 0
    cv2.rectangle(frame, (0, y), (min(385, width - 1), min(y + 62, height - 1)), (25, 29, 35), -1)
    frets = ", ".join(f"S{string} F{fret}" for string, fret, _ in fingering)
    title = f"{chord_name}  |  {frets}"
    scale = min(0.53, 0.53 * (min(385, width) - 20) /
                max(1, cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.53, 1)[0][0]))
    cv2.putText(frame, title, (10, y + 23), cv2.FONT_HERSHEY_SIMPLEX,
                max(0.25, scale), (255, 255, 255), 1, cv2.LINE_AA)
    status_color = (125, 239, 135) if positions is not None else (159, 210, 255)
    cv2.putText(frame, status, (10, y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1, cv2.LINE_AA)


def infer_positions(model, frame, args, chord=None, return_corners=False):
    from fret_geometry import inspect_targets, measured_wires
    fingering = chord.fingering if chord is not None else C_MAJOR
    options = {"imgsz": 640, "conf": min(args.nut_confidence, args.fret_confidence), "verbose": False}
    if args.device is not None:
        options["device"] = args.device
    result = model.predict(frame, **options)[0]
    lines = read_lines(result, args.nut_confidence, args.fret_confidence, args.point_confidence)
    solved, corners, error = _solve_lines(*lines)
    if error is not None:
        return (None, error, None) if return_corners else (None, error)
    positions, issue = inspect_targets(frame, corners, measured_wires(corners, *lines), fingering)
    status = issue or "Posisi senar dan fret terverifikasi"
    if positions is not None and (np.any(positions < 0) or np.any(positions >= (frame.shape[1], frame.shape[0]))):
        return (None, "Seluruh fret awal harus masuk dalam frame", None) if return_corners else (None, "Seluruh fret awal harus masuk dalam frame")
    return (positions, status, corners) if return_corners else (positions, status)


def process_image(cv2, model, source, args, chord=None):
    chord = chord or resolve_chord(getattr(args, "chord", "C"))
    frame = cv2.imread(str(source))
    if frame is None:
        raise RuntimeError(f"Cannot read image {source}")
    positions, status = infer_positions(model, frame, args, chord=chord)
    draw_overlay(cv2, frame, positions, status, chord_name=chord.label, fingering=chord.fingering, barre=chord.barre)
    if args.output is not None and not cv2.imwrite(str(args.output), frame):
        raise RuntimeError(f"Cannot write {args.output}")
    if not args.headless:
        cv2.imshow("GuitarVision", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    print(status)


def process_video(cv2, model, source, args, chord=None):
    from playing_area import PlayingAreaGuard

    chord = chord or resolve_chord(getattr(args, "chord", "C"))
    video = cv2.VideoCapture(source)
    writer = None
    counts = Counter()
    touch_detector = PlayingAreaGuard()
    frame_number = 0
    fps = video.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    started = time.perf_counter()
    try:
        if not video.isOpened():
            raise RuntimeError(f"Cannot open camera or video: {source}")
        while True:
            ok, frame = video.read()
            if not ok:
                if isinstance(source, int) and not counts:
                    raise RuntimeError(f"Camera {source} opened but did not return a frame")
                break
            positions, status, corners = infer_positions(model, frame, args, chord=chord, return_corners=True)
            now = time.perf_counter() if isinstance(source, int) else frame_number / fps
            frame_number += 1
            if touch_detector.update(frame, corners, chord.fingering, now):
                positions = None
                status = TOUCH_HIDDEN
            counts[status] += 1
            draw_overlay(cv2, frame, positions, status, chord_name=chord.label, fingering=chord.fingering, barre=chord.barre)
            if args.output is not None:
                if writer is None:
                    size = (frame.shape[1], frame.shape[0])
                    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                    if not writer.isOpened():
                        raise RuntimeError(f"Cannot open output {args.output} for writing")
                writer.write(frame)
            if not args.headless:
                cv2.imshow("GuitarVision", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
        if not counts:
            raise RuntimeError(f"No frames read from {source}")
    finally:
        video.release()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()
    elapsed = time.perf_counter() - started
    print(f"{sum(counts.values())} frames | {sum(counts.values()) / elapsed:.1f} processing FPS | {dict(counts)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--list-chords", action="store_true", help="Daftar chord dari dataset data teman")
    parser.add_argument("--source", default="0", help="Camera index, image file, or video file")
    parser.add_argument("--output", type=Path, help="Optional image or .mp4 output")
    parser.add_argument("--device", help="Ultralytics device, for example cpu or 0")
    parser.add_argument("--headless", action="store_true", help="Write output without opening a window")
    parser.add_argument("--nut-confidence", type=float, default=0.25)
    parser.add_argument("--fret-confidence", type=float, default=0.25)
    parser.add_argument("--point-confidence", type=float, default=0.50)
    parser.add_argument("--chord", default="C", help="Chord atau alias (mis. C, Am, D7, Asus4, Bb)")
    args = parser.parse_args()
    if args.list_chords:
        print_dataset_chords()
        return
    if not all(0 < v <= 1 for v in (args.nut_confidence, args.fret_confidence, args.point_confidence)):
        parser.error("Confidence thresholds must be greater than zero and at most 1")
    try:
        chord = resolve_chord(args.chord)
    except KeyError as error:
        parser.error(str(error))
    if args.headless and args.output is None:
        parser.error("--headless requires --output")
    if args.weights is None or args.weights.suffix.lower() != ".pt" or not args.weights.is_file():
        parser.error("--weights must point to the GuitarVision .pt checkpoint")
    source = int(args.source) if args.source.isdecimal() else Path(args.source)
    still = isinstance(source, Path) and source.suffix.lower() in IMAGE_SUFFIXES
    if isinstance(source, Path) and not source.is_file():
        parser.error("Source file does not exist")
    if args.output is not None:
        suffixes = IMAGE_SUFFIXES if still else {".mp4"}
        if args.output.suffix.lower() not in suffixes:
            parser.error("Use an image output for an image source and .mp4 for video or webcam")
        if args.output.exists():
            parser.error("Output already exists. Choose a new filename")
        args.output.parent.mkdir(parents=True, exist_ok=True)

    import cv2
    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    if model.task != "pose" or model.names != {0: "fret", 1: "nut"}:
        parser.error("Expected the GuitarVision pose model with fret and nut classes")
    if still:
        process_image(cv2, model, source, args, chord)
    else:
        process_video(cv2, model, source if isinstance(source, int) else str(source), args, chord)


if __name__ == "__main__":
    main()
