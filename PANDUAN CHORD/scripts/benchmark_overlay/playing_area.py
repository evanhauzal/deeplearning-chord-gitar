"""Keep chord guides off an occupied or poorly registered playing surface."""

from pathlib import Path
import sys

import cv2
import numpy as np

from calibrated_overlay import FRET_DISTANCE, FretTouchDetector, UNIT_CORNERS, project


class HandLocator:
    def __init__(self):
        vendor = Path(__file__).resolve().parents[2] / "third_party" / "opencv_zoo"
        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
        from mp_handpose import MPHandPose
        from mp_palmdet import MPPalmDet
        self.palms = MPPalmDet(str(vendor / "palm_detection_mediapipe_2023feb.onnx"), scoreThreshold=0.36)
        self.pose = MPHandPose(str(vendor / "handpose_estimation_mediapipe_2023feb.onnx"), confThreshold=0.55)

    def occupied(self, frame, areas):
        # Crop around the playable neck so a distant fretting hand still occupies
        # useful model pixels. Include the wrist and the area behind the neck.
        vertices = np.concatenate(areas)
        length = max(np.linalg.norm(area[2] - area[0]) for area in areas)
        width = max(np.linalg.norm(area[1] - area[0]) for area in areas)
        padding = max(42.0, 0.32 * length, 1.8 * width)
        origin = np.maximum(0, np.floor(vertices.min(axis=0) - padding)).astype(int)
        end = np.minimum(frame.shape[1::-1], np.ceil(vertices.max(axis=0) + padding)).astype(int)
        crop = frame[origin[1]:end[1], origin[0]:end[0]]
        if min(crop.shape[:2]) < 8:
            return False
        for palm in self.palms.infer(crop)[:3]:
            if not np.isfinite(palm).all() or min(palm[2:4] - palm[:2]) < 5:
                continue
            centers = palm[4:18].reshape(7, 2)
            if np.any(centers.max(axis=0) < 1) or np.any(centers.min(axis=0) >= np.array(crop.shape[1::-1]) - 1):
                continue
            hand = self.pose.infer(crop, palm.copy())
            # A palm can remain visible when individual fingertips are obscured.
            palm_points = centers[:5] + origin
            palm_points = np.vstack((palm_points, palm_points.mean(axis=0)))
            for area in areas:
                matrix = cv2.getPerspectiveTransform(area, UNIT_CORNERS)
                palm_uv = project(palm_points, matrix)
                if np.any(np.all((palm_uv > (0.02, 0.08)) & (palm_uv < (1.0, 0.92)), axis=1)):
                    return True
                if hand is not None:
                    points = hand[4:67].reshape(21, 3)[:, :2] + origin
                    tips = points[[8, 12, 16, 20]]
                    pads = 0.65 * tips + 0.35 * points[[7, 11, 15, 19]]
                    uv = project(np.vstack((tips, pads)), matrix)
                    if np.any(np.all((uv >= (-0.015, -0.08)) & (uv <= (1.025, 1.08)), axis=1)):
                        return True
        return False


def playing_area(grid, last_fret):
    matrix = cv2.getPerspectiveTransform(UNIT_CORNERS, grid)
    return project(((0.02, 0), (0.02, 1), (FRET_DISTANCE[last_fret], 0),
                    (FRET_DISTANCE[last_fret], 1)), matrix).astype(np.float32)


_SURFACE = np.float32(((0, 0), (0, 39), (119, 0), (119, 39)))


def board_image(frame, area):
    warp = cv2.getPerspectiveTransform(area, _SURFACE)
    rectified = cv2.warpPerspective(frame, warp, (120, 40))
    return cv2.GaussianBlur(cv2.cvtColor(rectified, cv2.COLOR_BGR2LAB), (3, 3), 0).astype(np.float32)


def board_change(before, after):
    delta = after - before
    delta[..., 0] -= np.median(delta[..., 0])
    differences = np.linalg.norm(delta, axis=2)
    # A fingertip occupies a small fraction of the entire board.
    local = cv2.blur(differences, (9, 7))
    return float(np.mean(differences > 22)), float(np.max(local))


def shifted_surface(reference, patch):
    # The wires are stationary in board coordinates, even when the guitar
    # moves in the camera image. Match the middle with room on every side.
    template = reference[6:-6, 10:-10, 0]
    if template.std() < 3:
        return False
    scores = cv2.matchTemplate(patch[..., 0], template, cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(scores)
    return (abs(y - 6) >= 3 or abs(x - 10) >= 5) and best > 0.65 and best - scores[6, 10] > 0.12


class PlayingAreaGuard:
    """Hide immediately, reveal only after consecutive fresh, clear observations."""

    def __init__(self, hands=None):
        self.hands = HandLocator() if hands is None else hands
        self.reset()

    def reset(self):
        self.appearance = FretTouchDetector()
        self.touching = False
        self.ready = False
        self.clear_since = None
        self.clear_frames = 0
        self.last_grid = None
        self.trusted_grid = None
        self.clean = None
        self.wire_reference = None
        self.covered = None
        self.last_fret = None

    def mark_lost(self):
        self.ready = False
        self.clear_since = None
        self.clear_frames = 0
        self.appearance.mark_lost()

    def update(self, frame, corners, fingering, now):
        if corners is None:
            self.mark_lost()
            return True
        grid = np.asarray(corners, dtype=np.float32)
        last_fret = max(4, max((fret for _, fret, _ in fingering), default=4))
        if last_fret != self.last_fret:
            self.clean = self.covered = None
            self.wire_reference = None
            self.mark_lost()
            self.last_fret = last_fret
        area = playing_area(grid, last_fret)
        if not np.isfinite(area).all() or not cv2.isContourConvex(area[[0, 1, 3, 2]]):
            self.mark_lost()
            return True
        areas = [area]
        spacing = max(2.0, np.linalg.norm(grid[1::2] - grid[::2], axis=1).min() / 5)
        if self.trusted_grid is not None:
            moved = np.linalg.norm(grid - self.trusted_grid, axis=1).max()
            if 0.55 * spacing < moved < 4 * spacing:
                areas.append(playing_area(self.trusted_grid, last_fret))
        jump = self.last_grid is not None and np.linalg.norm(grid - self.last_grid, axis=1).max() > 0.85 * spacing
        self.last_grid = grid.copy()
        patch = board_image(frame, area)
        if self.hands.occupied(frame, areas):
            self.touching = True
            self.covered = patch
            self.mark_lost()
            return True
        if self.wire_reference is not None and shifted_surface(self.wire_reference, patch):
            self.mark_lost()
            return True
        if jump:
            # A moving guitar is fine when the surface moves with its grid.
            if self.clean is None or board_change(self.clean, patch)[0] > 0.12:
                self.mark_lost()

        # A missing hand landmark is insufficient to declare release. Require the
        # open surface to match, or visible uncovering if the video began mid-chord.
        if self.touching and self.covered is not None:
            amount, peak = board_change(self.covered, patch)
            if amount < 0.035 and peak < 16:
                self.mark_lost()
                return True
        if self.clean is not None and not self.ready:
            amount, _ = board_change(self.clean, patch)
            if amount > 0.30:
                self.mark_lost()
                return True
        if self.appearance.update(frame, grid, fingering):
            self.touching = True
            self.ready = False
            self.clear_since = None
            self.clear_frames = 0
            return True
        if self.clear_since is None:
            self.clear_since = now
        self.clear_frames += 1
        if self.clear_frames < 3 or now - self.clear_since < 0.12:
            return True
        self.touching = False
        self.ready = True
        self.covered = None
        self.trusted_grid = grid.copy()
        if self.wire_reference is None:
            self.wire_reference = patch
        self.clean = patch
        return False
