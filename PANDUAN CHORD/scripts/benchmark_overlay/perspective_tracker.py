"""Track four fretboard corners through perspective changes."""

from dataclasses import dataclass

import cv2
import numpy as np

from calibrated_overlay import UNIT_CORNERS, calibration_transform, project


@dataclass
class ReferenceFrame:
    gray: np.ndarray
    grid: np.ndarray
    transform: np.ndarray
    features: np.ndarray
    feature_grid: np.ndarray


class PerspectiveTracker:
    def __init__(self, frame, corners, *, allow_single_anchor=False, single_anchor_grace=0):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners = np.asarray(corners, dtype=np.float32)
        original = self.make_reference(gray, corners, allow_single_anchor=allow_single_anchor)
        if original is None:
            raise ValueError("Detail gitar terlalu sedikit. Klik Batal, dekatkan gitar atau tambah cahaya, lalu coba lagi.")
        self.allow_single_anchor = allow_single_anchor
        self.single_anchor_grace = single_anchor_grace
        self.references = [original]
        self.last_grid = corners
        self.displayed_grid = None
        self.allow_keyframes = True
        self.last_verified = 0
        self.last_full_track = 0
        self.last_keyframe = 0
        self.frame = 0

    @staticmethod
    def make_reference(gray, grid, *, allow_single_anchor=False):
        transform = calibration_transform(grid, gray.shape)
        mask = np.zeros_like(gray)
        # Keep both tracking zones outside the first four fret spaces, where
        # a player is likely to cover the strings with moving fingers.
        regions = ((-0.85, 0.02, 56), (1.02, 2.15, 80))
        groups = []
        for start, end, limit in regions:
            area = project([(start, 0.04), (end, 0.04), (end, 0.96), (start, 0.96)], transform)
            if not np.isfinite(area).all() or np.max(np.abs(area)) > 4 * max(gray.shape):
                continue
            if not cv2.isContourConvex(area):
                continue
            mask.fill(0)
            cv2.fillConvexPoly(mask, np.rint(area).astype(np.int32), 255)
            group = cv2.goodFeaturesToTrack(gray, limit, 0.009, 4, mask=mask, blockSize=3)
            if group is not None:
                groups.append(group)
        if not groups:
            return None
        features = np.concatenate(groups)
        feature_grid = project(features[:, 0], np.linalg.inv(transform))
        both_sides = (len(groups) == 2 and min(map(len, groups)) >= 4
                      and len(features) >= 12 and np.ptp(feature_grid[:, 0]) >= 0.75
                      and np.ptp(feature_grid[:, 1]) >= 0.5)
        if both_sides:
            return ReferenceFrame(gray, grid, transform, features, feature_grid)
        if not allow_single_anchor:
            return None
        for side in (feature_grid[:, 0] < 0.10, feature_grid[:, 0] > 0.95):
            if (side.sum() >= 12 and np.ptp(feature_grid[side, 0]) >= 0.28
                    and np.ptp(feature_grid[side, 1]) >= 0.42):
                return ReferenceFrame(gray, grid, transform, features[side], feature_grid[side])
        return None

    def track_from(self, gray, reference, guess):
        predicted = project(reference.feature_grid, guess).reshape(-1, 1, 2)
        options = dict(winSize=(19, 19), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        forward, status, error = cv2.calcOpticalFlowPyrLK(
            reference.gray, gray, reference.features, np.ascontiguousarray(predicted), **options)
        good = status.ravel().astype(bool) & np.isfinite(forward).all(axis=(1, 2)) & (error.ravel() < 20)
        if good.sum() < 10:
            return None
        original, destination = reference.features[good], forward[good]
        back, status, _ = cv2.calcOpticalFlowPyrLK(
            gray, reference.gray, destination, original.copy(), **options)
        consistent = status.ravel().astype(bool) & (np.linalg.norm(back - original, axis=2).ravel() < 1.5)
        if consistent.sum() < 10:
            return None
        coords = reference.feature_grid[good][consistent]
        observations = destination[consistent, 0]
        sides = (coords[:, 0] < 0.10, coords[:, 0] > 0.95)
        if min(side.sum() for side in sides) < 3:
            can_use_one_side = self.allow_single_anchor or self.frame - self.last_full_track <= self.single_anchor_grace
            if can_use_one_side:
                side = max(sides, key=np.count_nonzero)
                corners = self.fit_similarity(coords[side], observations[side], reference, single_anchor=True)
                if corners is not None:
                    return corners, False
            return None
        matrix, inliers = cv2.findHomography(coords, observations, cv2.RANSAC, 1.9,
                                             maxIters=300, confidence=0.99)
        if matrix is not None:
            corners = self.verify_grid(matrix, inliers, coords, observations, reference)
            if corners is not None:
                return corners, True
        # A translation/rotation/zoom is constrained enough to remain usable
        # when a hand leaves too little cross-string texture for a homography.
        corners = self.fit_similarity(coords, observations, reference)
        return (corners, True) if corners is not None else None

    def fit_similarity(self, coords, observations, reference, *, single_anchor=False):
        if len(coords) < 10:
            return None
        xy = project(coords, reference.transform)
        motion, inliers = cv2.estimateAffinePartial2D(xy, observations, method=cv2.RANSAC,
                                                     ransacReprojThreshold=1.65, maxIters=400)
        if motion is None:
            return None
        scale = np.linalg.norm(motion[0, :2])
        if not 0.65 <= scale <= 1.55 or motion[0, 0] < 0.80 * scale:
            return None
        if single_anchor and (not 0.92 <= scale <= 1.08 or motion[0, 0] < 0.992 * scale):
            return None
        matrix = np.vstack((motion, (0., 0., 1.))) @ reference.transform
        corners = self.verify_grid(matrix, inliers, coords, observations, reference,
                                   affine=True, single_anchor=single_anchor)
        if corners is not None and single_anchor:
            # One side supports small motion. A large jump requires landmarks
            # across the board because the far side cannot be checked here.
            width = np.linalg.norm(self.last_grid[1::2] - self.last_grid[::2], axis=1).min()
            if np.linalg.norm(corners - self.last_grid, axis=1).max() > max(3, 0.14 * width):
                return None
        return corners

    @staticmethod
    def verify_grid(matrix, inliers, coords, observations, reference, *, affine=False, single_anchor=False):
        if matrix is None:
            return None
        accepted = inliers.ravel().astype(bool)
        spread = coords[accepted]
        if len(spread) < 10 or accepted.mean() < (0.74 if affine else 0.62):
            return None
        area = cv2.contourArea(cv2.convexHull(spread))
        if single_anchor:
            if np.ptp(spread[:, 0]) < 0.26 or np.ptp(spread[:, 1]) < 0.38 or area < 0.085:
                return None
        else:
            if np.ptp(spread[:, 0]) < 0.75 or np.ptp(spread[:, 1]) < (0.30 if affine else 0.48):
                return None
            if min(np.count_nonzero(spread[:, 0] < 0.10),
                   np.count_nonzero(spread[:, 0] > 0.95)) < 3:
                return None
            if area < (0.16 if affine else 0.28):
                return None
        residuals = np.linalg.norm(project(spread, matrix) - observations[accepted], axis=1)
        if np.median(residuals) > (0.85 if single_anchor else 1.05):
            return None
        corners = project(UNIT_CORNERS, matrix)
        try:
            calibration_transform(corners, reference.gray.shape)
        except ValueError:
            return None
        order = [0, 1, 3, 2]
        before = cv2.contourArea(reference.grid[order], oriented=True)
        after = cv2.contourArea(corners[order], oriented=True)
        lengths = np.linalg.norm(corners[1::2] - corners[::2], axis=1)
        # Reject flips and geometric collapse, even when some features fit.
        if not 0.38 <= after / before <= 2.4 or not 0.33 <= lengths[0] / lengths[1] <= 2.4:
            return None
        return corners

    def _add_keyframe(self, gray, corners):
        if not self.allow_keyframes:
            return
        reference = self.make_reference(gray, corners)
        if reference is not None:
            self.references = [self.references[0], *(self.references[1:] + [reference])[-2:]]
            self.last_keyframe = self.frame

    def update(self, frame):
        self.frame += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        original = self.references[0]
        if gray.shape != original.gray.shape:
            return None
        guess = cv2.getPerspectiveTransform(UNIT_CORNERS, self.last_grid)
        # Check the initial calibration frequently. An intermediate frame can
        # bridge a viewpoint change but cannot keep a lock alive indefinitely.
        grace_frames = 90
        check_original = len(self.references) == 1 or self.frame - self.last_verified >= 5
        partial = None
        if check_original:
            direct = self.track_from(gray, original, guess)
            if direct is not None:
                corners, both_sides = direct
                if both_sides:
                    self.last_verified = self.frame
                    self.last_full_track = self.frame
                    self.last_grid = corners
                    if self.frame - self.last_keyframe >= 8:
                        self._add_keyframe(gray, corners)
                    return self.display(corners)
                partial = corners
        if self.frame - self.last_verified < grace_frames:
            for reference in reversed(self.references[1:]):
                tracked = self.track_from(gray, reference, guess)
                if tracked is not None:
                    corners, both_sides = tracked
                    if both_sides:
                        self.last_full_track = self.frame
                        self.last_grid = corners
                        if self.frame - self.last_keyframe >= 8 and self.frame - self.last_verified < 45:
                            self._add_keyframe(gray, corners)
                        return self.display(corners)
                    if partial is None:
                        partial = corners
        if check_original and self.frame - self.last_verified >= 5:
            direct = self.track_from(gray, original, original.transform)
            if direct is not None:
                corners, both_sides = direct
                if both_sides:
                    self.last_verified = self.frame
                    self.last_full_track = self.frame
                    self.last_grid = corners
                    if self.frame - self.last_keyframe >= 8:
                        self._add_keyframe(gray, corners)
                    return self.display(corners)
                if partial is None:
                    partial = corners
        if partial is not None:
            self.last_grid = partial
            return self.display(partial)
        return None

    def recenter(self, frame, grid):
        if not self.allow_keyframes:
            return
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.shape != self.references[0].gray.shape:
            return
        self.last_grid = np.asarray(grid, dtype=np.float32)
        if self.frame - self.last_keyframe >= 3:
            reference = self.make_reference(gray, self.last_grid)
            if reference is not None:
                if self.frame - self.last_verified >= 15:
                    self.references = [reference]
                    self.last_verified = self.frame
                else:
                    self.references = [self.references[0], *(self.references[1:] + [reference])[-2:]]
                self.last_keyframe = self.frame

    def display(self, grid):
        if grid is not None and self.displayed_grid is not None:
            shift = np.linalg.norm(grid - self.displayed_grid, axis=1).max()
            string_spacing = np.linalg.norm(grid[1::2] - grid[::2], axis=1).min() / 5
            if shift < 0.65 * string_spacing:
                alpha = float(np.clip(shift / (0.65 * string_spacing), 0.38, 1.0))
                grid = (1.0 - alpha) * self.displayed_grid + alpha * grid
        self.displayed_grid = grid
        return grid
