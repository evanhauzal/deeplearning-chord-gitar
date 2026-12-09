#!/usr/bin/env python3
"""Practice the chords from the GuitarVision dataset on a video or webcam."""
import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from threading import Event
from time import perf_counter, sleep

import cv2
import numpy as np

from calibrated_overlay import UNIT_CORNERS, calibrated_marks, project, select_corners
from camera_guidance import CameraReadiness, framing_issue, render_preview
from chord_overlay import C_MAJOR, FretLine, TOUCH_HIDDEN, draw_markers, draw_overlay, has_consistent_spacing
from chord_shapes import dataset_chord_labels, print_dataset_chords, resolve_chord
from perspective_tracker import PerspectiveTracker
from playing_area import PlayingAreaGuard
from fret_geometry import inspect_targets, measured_wires, WireMotion

FRET_COUNT = 15
FRETS = 1 - 2 ** (-np.arange(1., FRET_COUNT + 1) / 12)
FRETS /= FRETS[3]
STRINGS = np.linspace(0., 1., 6)
GRID = np.stack(np.broadcast_arrays(FRETS[:, None], STRINGS), axis=-1)
WIDTH = 640


class PoseDetector:
    def __init__(self, model, threads=4):
        import onnxruntime as ort

        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        available = ort.get_available_providers()
        # Prefer a real GPU provider, but keep the same model portable on CPU.
        # DirectML is the zero-CUDA Windows path used by the web backend laptop.
        if "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif "DmlExecutionProvider" in available:
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.enable_mem_pattern = False
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=providers)
        self.provider = self.session.get_providers()[0]
        self.last_debug = {"provider": self.provider}
        self.input = self.session.get_inputs()[0].name

    def __call__(self, frame):
        h, w = frame.shape[:2]
        ratio = WIDTH / max(h, w)
        width, height = round(w * ratio), round(h * ratio)
        pad_w, pad_h = (-width) % 32, (-height) % 32
        left, top = pad_w // 2, pad_h // 2
        image = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
        image = cv2.copyMakeBorder(image, top, pad_h - top, left, pad_w - left,
                                   cv2.BORDER_CONSTANT, value=(114, 114, 114))
        pixels = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        raw = self.session.run(None, {self.input: pixels})[0][0].T
        if raw.shape[1] != 24:
            raise ValueError("Model harus YOLO Pose GuitarVision dengan dua kelas dan enam keypoint")
        scores = raw[:, 4:6].max(axis=1)
        classes = raw[:, 4:6].argmax(axis=1)
        groups = []
        raw_counts = {}
        for name, kind, limit in [("nut", 1, 0.18), ("fret", 0, 0.20)]:
            keep = (classes == kind) & (scores > limit) & np.isfinite(raw).all(axis=1)
            raw_counts[name] = int(keep.sum())
            anchors, selected_scores = raw[keep], scores[keep]
            boxes = anchors[:, :4].copy()
            boxes[:, :2] -= boxes[:, 2:] / 2
            selected = cv2.dnn.NMSBoxes(boxes.tolist(), selected_scores.tolist(), limit, 0.66)
            result = []
            for index in np.asarray(selected, dtype=int).ravel():
                keys = anchors[index, 6:].reshape(6, 3)
                if (keys[:, 2] < 0.40).sum() > 1 or min(keys[0, 2], keys[-1, 2]) < 0.30:
                    continue
                points = (keys[:, :2] - (left, top)) / ratio
                line = FretLine(points, float(selected_scores[index]))
                if line.width < 10:
                    continue
                order = (points - points[0]) @ line.across / line.width**2
                if np.min(np.diff(order)) >= 0.035:
                    result.append(line)
            groups.append(result)
        self.last_debug = {"provider": self.provider, "raw_nut": raw_counts["nut"],
                           "raw_fret": raw_counts["fret"], "nut": len(groups[0]),
                           "fret": len(groups[1])}
        return groups


class YoloPoseDetector:
    def __init__(self, model, imgsz=640, conf=0.18, iou=0.66, device=None):
        import torch
        from ultralytics import YOLO

        self.model = YOLO(str(model), task="pose")
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        if device is None:
            device = 0 if torch.cuda.is_available() else "cpu"
        self.device = device

    def __call__(self, frame):
        result = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )[0]
        if result.boxes is None or not len(result.boxes):
            return [], []
        assert tuple(result.keypoints.data.shape[1:]) == (6, 3)
        result = result.cpu().numpy()
        groups = {"nut": [], "fret": []}
        for cls, score, keys in zip(result.boxes.cls, result.boxes.conf, result.keypoints.data):
            kind = result.names[int(cls)]
            if kind not in groups or score < (0.18 if kind == "nut" else 0.20):
                continue
            if not np.isfinite(keys).all() or (keys[:, 2] < 0.40).sum() > 1 or min(keys[0, 2], keys[-1, 2]) < 0.30:
                continue
            points = keys[:, :2].astype(float)
            line = FretLine(points, float(score))
            if line.width < 10:
                continue
            order = (points - points[0]) @ line.across / line.width**2
            if np.min(np.diff(order)) >= 0.035:
                groups[kind].append(line)
        return groups["nut"], groups["fret"]


def load_detector(model_path, threads=4):
    path = Path(model_path)
    if path.suffix.lower() == ".pt":
        return YoloPoseDetector(path)
    if path.suffix.lower() == ".onnx":
        return PoseDetector(path, threads=threads)
    raise ValueError(f"Format model tidak didukung: {path.suffix}")


def indexed_wires(distances, width):
    """Fit equal-tempered fret spacing under a 1D projective transform."""
    observed = []
    labels = []
    for i in range(min(3, len(distances) - 1)):
        for j in range(i + 1, min(i + 5, len(distances))):
            for first in range(i, min(i + 3, 5)):
                for second in range(first + j - i, min(first + j - i + 2, FRET_COUNT)):
                    observed.append((distances[i], distances[j]))
                    labels.append((first, second))

    x0, x1 = FRETS[np.array(labels)].T
    d0, d1 = np.array(observed).T
    slope = (1 / d0 - 1 / d1) / (1 / x0 - 1 / x1)
    intercept = 1 / d0 - slope / x0
    curvature = intercept / slope
    valid = (slope > 0) & (curvature >= -0.30) & (curvature < 0.70)
    if not valid.any():
        return
    predicted = 1 / (slope[valid, None] / FRETS + intercept[valid, None])
    gaps = np.diff(np.column_stack((np.zeros(len(predicted)), predicted)), axis=1)
    physical = (predicted[:, 0] >= width * 0.15) & (predicted[:, 0] <= width * 2.0)
    residuals = np.abs(distances[None, None, :] - predicted[:, :, None])
    nearest = residuals.argmin(axis=2)
    relative = np.take_along_axis(residuals, nearest[:, :, None], axis=2)[..., 0] / gaps
    matches = relative < 0.24
    matches[:, 1:] &= nearest[:, 1:] != nearest[:, :-1]
    good = physical & (matches.sum(axis=1) >= 4) & matches[:, :4].any(axis=1)
    if not good.any():
        return
    scores = (matches * (1 - relative)).sum(axis=1) + 0.4 * matches[:, :4].sum(axis=1)
    scores[~good] = -1
    best = scores.argmax()
    # Similar scores with a different early-fret index are insufficient evidence.
    alternatives = good & (scores > scores[best] - 0.65)
    if np.any(np.abs(predicted[alternatives, 1] - predicted[best, 1]) > 0.43 * gaps[best, 1]):
        return
    indices = np.flatnonzero(matches[best])
    return indices, nearest[best, indices], float(scores[best]), predicted[best, 0]


def guitar_grid(nuts, frets, shape):
    if len(frets) < 4:
        return None
    centers = np.array([f.center for f in frets])
    options = []
    strongest_nut = max((nut.score for nut in nuts), default=0.)
    for nut in nuts:
        if nut.score < strongest_nut - 0.22:
            continue
        across = nut.across / nut.width
        normal = np.array([across[1], -across[0]])
        offsets = centers - nut.center
        rough = offsets @ normal
        span = np.array([f.width for f in frets]) / nut.width
        aligned = np.array([f.across / f.width @ across for f in frets]) > 0.76
        valid = aligned & (span > 0.55) & (span < 2.4)
        for sign in (-1, 1):
            candidates = np.flatnonzero(valid & (sign * rough > nut.width * 0.12))
            if len(candidates) < 4:
                continue
            direction = offsets[candidates] / np.linalg.norm(offsets[candidates], axis=1, keepdims=True)
            axis = np.median(direction, axis=0)
            axis /= np.linalg.norm(axis)
            along = offsets @ axis
            lateral = np.abs(offsets @ [-axis[1], axis[0]])
            corridor = lateral < (0.23 * nut.width + 0.06 * np.abs(along))
            behind = valid & corridor & (along < -0.30 * nut.width) & (along > -3.0 * nut.width)
            if np.count_nonzero(behind) >= 2:
                continue
            candidates = [i for i in candidates[np.argsort(along[candidates])] if corridor[i]]
            distinct = []
            for i in candidates:
                if distinct and along[i] - along[distinct[-1]] < max(2., 0.10 * nut.width):
                    if frets[i].score > frets[distinct[-1]].score:
                        distinct[-1] = i
                else:
                    distinct.append(i)
            if len(distinct) < 4:
                continue
            fitted = indexed_wires(along[distinct], nut.width)
            if fitted is None:
                continue
            indices, wires, score, spacing = fitted
            early = indices < 6
            if early.sum() >= 3:
                indices, wires = indices[early], wires[early]
            if np.any(behind & (along < -0.6 * spacing)):
                score -= 2.0
            source = np.vstack((np.column_stack((np.zeros(6), STRINGS)), GRID[indices].reshape(-1, 2)))
            target = np.vstack((nut.points, *(frets[distinct[i]].points for i in wires)))
            matrix, inliers = cv2.findHomography(source, target, cv2.RANSAC, max(1.8, 0.11 * nut.width))
            if matrix is None or np.mean(inliers) < 0.68:
                continue
            if np.median(np.linalg.norm(project(source[:6], matrix) - nut.points, axis=1)) > 0.12 * nut.width:
                continue
            corners = project(UNIT_CORNERS, matrix)
            if not valid_corners(corners, shape):
                continue
            options.append((score + 1.1 * nut.score, corners))
    if not options:
        return None
    options.sort(key=lambda item: item[0], reverse=True)
    score, best = options[0]
    for alternative_score, alternative in options[1:]:
        if score - alternative_score > 1.5:
            break
        if not compatible(best, alternative):
            return None
    return best


def valid_corners(corners, shape):
    return bool(np.isfinite(corners).all() and np.all(corners >= 0)
                and np.all(corners < (shape[1], shape[0]))
                and cv2.isContourConvex(corners[[0, 1, 3, 2]])
                and cv2.contourArea(corners[[0, 1, 3, 2]]) >= 180)


def compatible(a, b):
    width = np.linalg.norm(a[0] - a[1])
    return np.max(np.linalg.norm(a - b, axis=1)) <= max(5.0, 0.35 * width)


def visible_nut_grid(image, frets):
    """Confirm a distinct nut bar beyond a sequence of four aligned fret wires."""
    wires = [line for line in frets if line.score >= 0.40]
    if len(wires) < 4:
        return None
    seed = max(wires, key=lambda line: line.score)
    across = seed.across / seed.width
    normal = np.array([across[1], -across[0]])
    wires = [line for line in wires if line.across @ across >= 0.84 * line.width
             and 0.65 * seed.width <= line.width <= 1.55 * seed.width
             and abs((line.center - seed.center) @ across) <= 1.5 * seed.width]
    ordered = sorted(wires, key=lambda line: line.center @ normal)
    if len(ordered) < 4:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    grids = []
    for sequence in (ordered, ordered[::-1]):
        early = [sequence[0]]
        for wire in sequence[1:]:
            if np.linalg.norm(wire.center - early[-1].center) > max(3, 0.25 * seed.width):
                early.append(wire)
            if len(early) == 4:
                break
        if len(early) < 4:
            continue
        for nut, contrast in nut_bars(gray, early[0], early[1]):
            if not has_consistent_spacing(nut, early):
                continue
            src = np.vstack((np.column_stack((np.zeros(6), STRINGS)), GRID[:4].reshape(-1, 2)))
            dst = np.vstack((nut.points, *(wire.points for wire in early)))
            matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, max(1.8, 0.12 * nut.width))
            if matrix is None or np.mean(inliers) < 0.75:
                continue
            if np.median(np.linalg.norm(project(src[:6], matrix) - nut.points, axis=1)) > 0.16 * nut.width:
                continue
            corners = project(UNIT_CORNERS, matrix)
            if valid_corners(corners, image.shape):
                grids.append((contrast, corners))
    if not grids:
        return None
    score, best = max(grids, key=lambda item: item[0])
    if any(contrast > 0.77 * score and not compatible(best, corners) for contrast, corners in grids):
        return None
    return best


def nut_bars(gray, first, second, *, min_relative_width=0.055):
    step = first.points - second.points
    pitch = np.linalg.norm(step.mean(axis=0))
    if not 0.40 * first.width < pitch < 2.0 * first.width:
        return
    ratios = np.arange(0.48, 1.98, 0.015)
    width_fractions = np.linspace(0.08, 0.92, 23)
    starts = first.points[0] + width_fractions[:, None] * first.across
    steps = step[0] + width_fractions[:, None] * (step[-1] - step[0])
    wing = 12
    for skew in (0., -0.06, 0.06, -0.12, 0.12, -0.18, 0.18):
        offset = (2 * width_fractions - 1) * skew
        coords = starts[:, None] + (ratios + offset[:, None])[:, :, None] * steps[:, None]
        samples = cv2.remap(gray, coords[..., 0].astype(np.float32), coords[..., 1].astype(np.float32),
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        sides = np.maximum(samples[:, :-2 * wing], samples[:, 2 * wing:])
        contrast = np.quantile(samples[:, wing:-wing] - sides, 0.30, axis=0)
        column = int(np.argmax(contrast)) + wing
        score = float(contrast[column - wing])
        if score < 50 or not 0.65 <= ratios[column] <= 1.65:
            continue
        profile = np.median(samples, axis=0)
        floor = max(profile[column - wing], profile[column + wing])
        half = (profile[column] + floor) / 2
        left = right = column
        while left > 0 and profile[left - 1] > half:
            left -= 1
        while right < len(profile) - 1 and profile[right + 1] > half:
            right += 1
        thickness = (right - left + 1) * 0.015 * pitch
        if not max(2., min_relative_width * first.width) <= thickness <= 0.32 * pitch:
            continue
        points = first.points + (ratios[column] + (2 * STRINGS - 1) * skew)[:, None] * step
        yield FretLine(points, 1.0), score


@dataclass(frozen=True)
class GridEvidence:
    corners: np.ndarray | None
    corroborated: bool = False
    anchor: FretLine | None = None
    lines: tuple | None = None


def outer_nut_evidence(image, nuts, frets):
    """Look beyond a possible misclassified F1 for a distinctly wider nut bar."""
    if not frets:
        return None
    gray = None
    hits = []
    for nut in sorted(nuts, key=lambda line: line.score, reverse=True)[:3]:
        if nut.score < 0.43:
            continue
        across = nut.across / nut.width
        normal = np.array([across[1], -across[0]])
        aligned = [line for line in frets if line.score >= 0.40
                   and line.across @ across > 0.84 * line.width
                   and 0.64 * nut.width < line.width < 1.60 * nut.width
                   and abs((line.center - nut.center) @ across) < 0.55 * nut.width]
        for sign in (-1, 1):
            ordered = sorted(((sign * ((line.center - nut.center) @ normal), line) for line in aligned
                              if sign * ((line.center - nut.center) @ normal) > 0.12 * nut.width),
                             key=lambda item: item[0])
            if len(ordered) < 3 or not 0.46 * nut.width < ordered[0][0] < 1.65 * nut.width:
                continue
            if ordered[-1][0] < 1.8 * ordered[0][0]:
                continue
            if gray is None:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            for witness, contrast in nut_bars(gray, nut, ordered[0][1], min_relative_width=0.11):
                if contrast >= 86 and np.all(witness.points >= 0) and np.all(witness.points < image.shape[1::-1]):
                    hits.append((contrast, witness))
    if not hits:
        return None
    score, best = max(hits, key=lambda item: item[0])
    if any(contrast >= 0.78 * score and np.linalg.norm(line.center - best.center) > 0.40 * best.width
           for contrast, line in hits):
        return None
    return best


def agrees_with_nut(corners, anchor):
    """A real nut lies near u=0, even when its visible strip is off-center."""
    matrix = cv2.getPerspectiveTransform(corners, UNIT_CORNERS)
    u, v = project(anchor.center, matrix)
    return bool(np.isfinite([u, v]).all() and abs(u) < 0.14 and -0.25 <= v <= 1.25)


def has_reverse_evidence(corners, nuts):
    matrix = cv2.getPerspectiveTransform(corners, UNIT_CORNERS)
    across = corners[1] - corners[0]
    for nut in nuts:
        if nut.score < 0.45 or nut.across @ across < 0.77 * nut.width * np.linalg.norm(across):
            continue
        u, v = project(nut.center, matrix)
        if 1.32 < u < 4 and -0.35 < v < 1.35:
            return True
    return False


def single_view_evidence(detector, image):
    nuts, frets = detector(image)
    candidate = outer_nut_evidence(image, nuts, frets)
    corners, corroborated = detect_grid_from_lines(detector, image, nuts, frets)
    if candidate is not None and (corners is None or not agrees_with_nut(corners, candidate)):
        # Do not lock to a fret when a wider, headstock-side bar contradicts it.
        return GridEvidence(None, anchor=candidate)
    if corners is not None and has_reverse_evidence(corners, nuts):
        return GridEvidence(None)
    return GridEvidence(corners, corroborated, candidate, (nuts, frets))


def nut_support(evidence):
    if evidence.corners is None or evidence.lines is None:
        return 0.
    grid = evidence.corners
    width = np.linalg.norm(grid[1]-grid[0])
    neck = np.linalg.norm(grid[2:].mean(axis=0)-grid[:2].mean(axis=0))
    if neck / max(1., width) < 1.12:
        return 0.
    return max((line.score for line in evidence.lines[0] if agrees_with_nut(grid,line)), default=0.)


def transformed_evidence(evidence, matrix):
    """Map evidence from an augmented view back into camera coordinates."""
    def mapped(points):
        points = np.asarray(points, dtype=np.float32)
        shape = points.shape
        return cv2.transform(points.reshape(1, -1, 2), matrix)[0].reshape(shape)

    corners = mapped(evidence.corners) if evidence.corners is not None else None
    anchor = (FretLine(mapped(evidence.anchor.points), evidence.anchor.score)
              if evidence.anchor is not None else None)
    lines = (tuple([FretLine(mapped(line.points), line.score) for line in group]
                   for group in evidence.lines) if evidence.lines is not None else None)
    return GridEvidence(corners, evidence.corroborated, anchor, lines)


def rotated_view_evidence(detector, image, angle):
    center = ((image.shape[1] - 1) / 2, (image.shape[0] - 1) / 2)
    rotation = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, rotation, image.shape[1::-1], flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
    evidence = single_view_evidence(detector, rotated)
    return transformed_evidence(evidence, cv2.invertAffineTransform(rotation))


def detect_evidence(detector, image):
    original = single_view_evidence(detector, image)
    support = nut_support(original)
    if support >= .74:
        return original
    # A webcam or left-handed view may reverse the common training orientation.
    # Preserve string identities when returning coordinates to the camera view.
    flipped = single_view_evidence(detector, cv2.flip(image, 1))
    other = nut_support(flipped)
    def reflect(points):
        result = points.copy()
        result[...,0] = image.shape[1] - 1 - result[...,0]
        return result
    best, best_support = original, support
    if flipped.corners is not None:
        grid = reflect(flipped.corners)
        reflected = GridEvidence(
            grid, flipped.corroborated,
            FretLine(reflect(flipped.anchor.points), flipped.anchor.score) if flipped.anchor else None,
            tuple([FretLine(reflect(line.points), line.score) for line in group] for group in flipped.lines),
        )
        if support > .55 and other > .55 and abs(support-other) < .12 and not compatible(original.corners, grid):
            return GridEvidence(None)
        if other > best_support:
            best, best_support = reflected, other

    # Pose training is strongest near horizontal. When the ordinary/mirrored
    # views are weak, normalize a diagonal neck before inference and map every
    # keypoint back. Cache the successful sign for later re-locks.
    preferred = getattr(detector, "preferred_angle", None)
    angles = ([preferred] if preferred in (-32, 32) else []) + [a for a in (-32, 32) if a != preferred]
    if best_support < .58:
        for angle in angles:
            rotated = rotated_view_evidence(detector, image, angle)
            rotated_support = nut_support(rotated)
            if rotated_support > best_support:
                best, best_support = rotated, rotated_support
                detector.preferred_angle = angle
            if best_support >= .62:
                break

    # AutoOverlay still requires two compatible frames, so moderate confidence
    # is enough here; geometric consistency supplies the second safety gate.
    if best.corners is not None and best_support >= .36:
        return best
    return GridEvidence(None, anchor=best.anchor)


def detect_grid(detector, image):
    evidence = detect_evidence(detector, image)
    return evidence.corners, evidence.corroborated


def detect_grid_from_lines(detector, image, nuts, frets):
    visible = visible_nut_grid(image, frets)
    if visible is not None:
        return visible, True
    primary = guitar_grid(nuts, frets, image.shape)
    if not nuts:
        return primary, False
    nut = max(nuts, key=lambda line: line.score)
    across = nut.across / nut.width
    nearby = [line.points for line in frets
              if (line.across @ across) > 0.76 * line.width
              and abs((line.center - nut.center) @ across) < 1.6 * nut.width
              and np.linalg.norm(line.center - nut.center) < 12 * nut.width]
    if len(nearby) < 4:
        return primary, False
    points = np.vstack([nut.points, *nearby])
    margin = max(15, 0.75 * nut.width)
    left, top = np.maximum(0, np.floor(points.min(axis=0) - margin)).astype(int)
    right, bottom = np.minimum(image.shape[1::-1], np.ceil(points.max(axis=0) + margin)).astype(int)
    if max(right - left, bottom - top) > 0.82 * max(image.shape[:2]):
        return primary, False
    crop = image[top:bottom, left:right]
    focused = guitar_grid(*detector(crop), crop.shape)
    if focused is None:
        return primary, False
    focused += (left, top)
    if np.linalg.norm(focused[:2].mean(axis=0) - nut.center) > 0.33 * nut.width:
        return primary, False
    if primary is None:
        return focused, False
    return (0.7 * focused + 0.3 * primary if compatible(focused, primary) else primary), False


def marks_for_grid(corners, fingering=C_MAJOR):
    if corners is None:
        return None
    matrix = cv2.getPerspectiveTransform(UNIT_CORNERS, corners)
    return calibrated_marks(matrix, fingering)


class AutoOverlay:
    def __init__(self, detector, detect_every=5, refresh_every=None):
        self.detector = detector
        self.detect_every = detect_every
        self.refresh_every = detect_every * 4 if refresh_every is None else refresh_every
        self.tracker = None
        self.pending = None
        self.age = 0
        self.frame = 0
        self.verify_next = False
        self.evidence = None

    def update(self, image):
        corners, status = self.update_grid(image)
        return marks_for_grid(corners), status

    def update_grid(self, image):
        self.evidence = None
        self.frame += 1
        self.age += 1
        tracked = self.tracker.update(image) if self.tracker is not None else None
        if tracked is None or self.verify_next or self.frame % self.detect_every == 0 or self.age > 40:
            self.verify_next = False
            evidence = detect_evidence(self.detector, image)
            self.evidence = evidence
            candidate = evidence.corners
            if tracked is not None and evidence.anchor is not None and not agrees_with_nut(tracked, evidence.anchor):
                self.tracker = None
                tracked = None
            stable = self.pending is not None and candidate is not None and compatible(self.pending, candidate)
            self.pending = candidate
            if tracked is not None and candidate is not None:
                if compatible(tracked, candidate):
                    self.age = 0
                    if self.frame % self.refresh_every == 0:
                        self.tracker.recenter(image, 0.65 * tracked + 0.35 * candidate)
                    return tracked, "Posisi leher gitar ditemukan"
                # Wait for a second agreement before moving a live lock.
                # A contradictory visible nut above still clears it immediately.
                if stable:
                    self.tracker = None
                    tracked = None
                else:
                    self.verify_next = True
                    return None, "Menunggu konfirmasi posisi fret."
            if stable and (tracked is None or self.age > 40):
                self.activate(image, candidate)
                return candidate, "Posisi leher gitar ditemukan"
            if tracked is None and evidence.anchor is not None and candidate is None:
                return None, "Fret awal belum pasti. Lepaskan jari sebentar atau klik Kalibrasi gitar."
        if tracked is not None:
            return tracked, "Posisi leher gitar ditemukan"
        return None, "Arahkan kamera agar bilah awal dan kawat fret terlihat."

    def activate(self, image, candidate):
        displayed_grid = self.tracker.displayed_grid if self.tracker is not None else None
        try:
            self.tracker = PerspectiveTracker(image, candidate, single_anchor_grace=8)
            if displayed_grid is not None:
                self.tracker.displayed_grid = displayed_grid
        except ValueError:
            self.tracker = None
        self.age = 0
        return marks_for_grid(candidate)


def run_video(source, tracker, output, get_chord, publish=None, stop=None, take_calibration=None,
              hide_on_touch=True, *, on_camera=None, on_guidance=None):
    video = cv2.VideoCapture(source)
    writer = None
    frames = shown = 0
    manual = None
    generation = 0
    camera = isinstance(source, int)
    last_frame = None
    empty_reads = 0
    touch_detector = None
    readiness = CameraReadiness()
    observed = None
    motion = None
    observed_at = -1.
    previous_fingering = None
    try:
        if hide_on_touch:
            touch_detector = PlayingAreaGuard()
        if not video.isOpened():
            if camera:
                raise RuntimeError("Kamera tidak bisa dibuka. Periksa izin kamera dan tutup aplikasi lain yang memakainya.")
            raise RuntimeError(f"Tidak bisa membuka video {source}")
        fps = video.get(cv2.CAP_PROP_FPS)
        fps = fps if np.isfinite(fps) and fps > 0 else 30.
        started = perf_counter()
        while stop is None or not stop.is_set():
            ok, frame = video.read()
            if not ok:
                if not camera:
                    break
                empty_reads += 1
                if touch_detector is not None:
                    touch_detector.mark_lost()
                if publish is not None and last_frame is not None:
                    if on_camera is not None:
                        on_camera(last_frame, None, get_chord(), False, disconnected=True)
                    observed = None
                    if on_guidance is not None:
                        level, hint = readiness.update(perf_counter(), "Periksa sambungan kamera.")
                        on_guidance(None, level, hint)
                    status = TOUCH_HIDDEN if touch_detector is not None and touch_detector.touching else "Menunggu gambar dari kamera..."
                    publish(last_frame, None, status, generation)
                if empty_reads >= 6:
                    raise RuntimeError("Gambar kamera terputus. Periksa sambungan atau izin kamera, lalu buka aplikasi lagi.")
                if stop is not None:
                    stop.wait(0.06)
                else:
                    sleep(0.06)
                continue
            empty_reads = 0
            if publish is not None:
                last_frame = frame
            request = take_calibration() if take_calibration is not None else None
            if request is not None:
                generation, manual = request
                observed = None
                readiness = CameraReadiness()
                if touch_detector is not None:
                    touch_detector.reset()
                if manual is None:
                    tracker = AutoOverlay(tracker.detector, tracker.detect_every, tracker.refresh_every)
            if manual is None:
                active_tracker = getattr(tracker, "tracker", None)
                if active_tracker is not None:
                    active_tracker.allow_keyframes = touch_detector is None or not touch_detector.touching
                corners, status = tracker.update_grid(frame)
            else:
                manual.allow_keyframes = touch_detector is None or not touch_detector.touching
                corners = manual.update(frame)
                status = ("Kalibrasi aktif. Titik mengikuti leher gitar." if corners is not None
                          else "Titik disembunyikan. Kembalikan gitar ke sudut kalibrasi atau klik Kalibrasi gitar untuk menandai ulang.")
            chord = get_chord()
            now = perf_counter() if camera else frames / fps
            if chord.fingering != previous_fingering:
                readiness = CameraReadiness()
                previous_fingering = chord.fingering
            fresh = tracker.evidence if manual is None else None
            measured_grid = corners
            if manual is not None and corners is not None and (observed is None or frames % 5 == 0):
                fresh = GridEvidence(corners, lines=tracker.detector(frame))
            if corners is None:
                observed = None
            elif fresh is not None:
                if fresh.lines is None:
                    observed = None
                else:
                    observed = measured_wires(corners, *fresh.lines, anchor=fresh.anchor, manual=manual is not None,
                                              corroborated=fresh.corroborated and fresh.corners is not None
                                              and compatible(corners, fresh.corners))
                    observed_at = now
                    motion = WireMotion(frame, corners, observed)
            if now - observed_at > .5:
                observed = None
                if manual is None:
                    tracker.verify_next = True
            hidden = touch_detector is not None and touch_detector.update(frame, corners, chord.fingering, now)
            touching = touch_detector is not None and touch_detector.touching
            settling = hidden and touch_detector is not None and touch_detector.clear_since is not None
            marks = None
            issue = framing_issue(frame.shape, corners, marks_for_grid(corners, chord.fingering))
            if issue is None and (not touching or settling):
                if observed is not None and fresh is None and motion is not None:
                    measured_grid = motion.follow(frame, corners, max(f for _,f,_ in chord.fingering))
                marks, issue = inspect_targets(frame, measured_grid, observed, chord.fingering)
                if not hidden and issue is not None and manual is None:
                    tracker.verify_next = True
            if hidden and issue is None and not touching and not settling:
                issue = "Tahan sebentar sampai posisi senar stabil."
            level, hint = readiness.update(now, issue, touching=touching and not settling and corners is not None)
            if hidden and level == "ready":
                level, hint = "checking", "Menunggu senar terlihat stabil."
            if hidden or level != "ready":
                marks = None
            visible_corners = corners if marks is not None else None
            status = TOUCH_HIDDEN if hidden or touching else (hint or status)
            if on_guidance is not None:
                on_guidance(marks, level, hint)
            if on_camera is not None:
                on_camera(frame, corners, chord, touching)
            frames += 1
            shown += visible_corners is not None
            if output:
                if writer is None:
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise RuntimeError(f"Tidak bisa menulis {output}")
                view = frame.copy() if publish is not None else frame
                draw_overlay(cv2, view, marks, status,
                             hud_bottom=True, chord_name=chord.label, fingering=chord.fingering, barre=chord.barre)
                writer.write(view)
            if publish is not None:
                publish(frame, visible_corners, status, generation)
            if not camera and stop is not None and stop.wait(max(0, started + frames / fps - perf_counter())):
                break
        if not frames:
            if stop is not None and stop.is_set():
                return
            raise RuntimeError("Sumber tidak menghasilkan frame")
        print(f"Overlay {shown}/{frames} | {frames / (perf_counter() - started):.1f} FPS pemrosesan")
    finally:
        video.release()
        if writer is not None:
            writer.release()


def default_model_path():
    root = Path(__file__).resolve().parents[2]
    preferred = root / "outputs/model_benchmark/gv_yolo_pose_v1/benchmark/yolo26s-pose/weights/best.pt"
    if preferred.is_file():
        return preferred
    return root / "outputs/guifir_benchmark/runtime/guifir_eval.onnx"


def preview_video(source, tracker, output, initial_label):
    """Preview the camera with guidance separate from the chord overlay."""
    labels = dataset_chord_labels()
    options = tuple(resolve_chord(label) for label in labels)
    initial = resolve_chord(initial_label)
    index = next((i for i, label in enumerate(labels) if label.casefold() == initial_label.casefold()), None)
    if index is None:
        index = options.index(initial)
    window = "GuitarVision"
    slider = "Chord"
    stop = Event()
    pending = None
    generation = 0
    chord = options[index]
    last_index = -1
    level, hint = "checking", "Arahkan kamera ke nut dan fret yang dipakai."
    camera_marks = None
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.createTrackbar(slider, window, index, len(labels) - 1, lambda _: None)

        def get_chord():
            nonlocal chord, last_index
            selected = cv2.getTrackbarPos(slider, window)
            if 0 <= selected < len(labels) and selected != last_index:
                last_index = selected
                chord = options[selected]
                cv2.setWindowTitle(window, f"GuitarVision - {labels[selected]} | C: kalibrasi | A: otomatis | Q: keluar")
            return chord

        def take_calibration():
            nonlocal pending
            request, pending = pending, None
            return request

        def on_guidance(marks, state, message):
            nonlocal level, hint, camera_marks
            level, hint, camera_marks = state, message, marks

        def publish(frame, visible_corners, _status, _generation):
            nonlocal pending, generation
            view = frame.copy()
            if camera_marks is not None and visible_corners is not None:
                draw_markers(cv2, view, camera_marks, chord.fingering, barre=chord.barre)
            cv2.imshow(window, render_preview(view, level, hint))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                stop.set()
            elif key == ord("c"):
                corners = select_corners(window, frame)
                if corners is not None:
                    try:
                        manual = PerspectiveTracker(frame, corners)
                    except ValueError as error:
                        print(f"Kalibrasi gagal: {error}")
                    else:
                        generation += 1
                        pending = generation, manual
            elif key == ord("a"):
                generation += 1
                pending = generation, None

        run_video(source, tracker, output, get_chord, publish, stop, take_calibration, on_guidance=on_guidance)
    finally:
        cv2.destroyAllWindows()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", default="0", help="Indeks kamera atau file video")
    cli.add_argument("--model", type=Path, default=default_model_path())
    cli.add_argument("--output", type=Path)
    cli.add_argument("--headless", action="store_true")
    cli.add_argument("--chord", default="C",
                     help="Chord awal atau alias, atau chord yang digunakan pada mode headless")
    cli.add_argument("--list-chords", action="store_true", help="Daftar chord dari dataset data teman")
    args = cli.parse_args()
    if args.list_chords:
        print_dataset_chords()
        return
    if args.headless and args.output is None:
        cli.error("--headless memerlukan --output")
    if (not args.headless and sys.platform.startswith("linux")
            and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))):
        cli.error("Sesi Linux ini tidak memiliki tampilan desktop. Gunakan --headless --source VIDEO --output HASIL.mp4.")
    if not args.model.is_file():
        cli.error(f"Model tidak ditemukan: {args.model}")
    if args.output and (args.output.suffix.lower() != ".mp4" or args.output.exists()):
        cli.error("--output perlu nama MP4 baru")
    try:
        initial = resolve_chord(args.chord)
    except KeyError as error:
        cli.error(str(error))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    tracker = AutoOverlay(load_detector(args.model))
    source = int(args.source) if args.source.isdecimal() else args.source
    try:
        if args.headless:
            run_video(source, tracker, args.output, lambda: initial)
        else:
            preview_video(source, tracker, args.output, args.chord)
    except (RuntimeError, ValueError, OSError, cv2.error) as error:
        cli.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
