"""Panduan kamera web yang memakai OverlayV2 (YOLO-Pose + taper homography) dan fallback manual."""
from __future__ import annotations

from dataclasses import replace
import json
import sys
import threading
from pathlib import Path
from time import monotonic, perf_counter

import cv2
import numpy as np
from PIL import Image

from backend.services.fret_service import ROOT, chord

SOURCE = ROOT / "PANDUAN CHORD" / "scripts" / "benchmark_overlay"
V2_SOURCE = ROOT / "PANDUAN CHORD" / "scripts" / "v2"
V2_CONFIG = ROOT / "PANDUAN CHORD" / "outputs" / "v2_scientific" / "phase2" / "best_v2_config.json"
V2_TUNING = ROOT / "PANDUAN CHORD" / "outputs" / "v2_scientific" / "phase4" / "tuning_results.json"
V2_DEFAULT_PT = (ROOT / "PANDUAN CHORD" / "outputs" / "v2_scientific" / "phase4"
                 / "runs_stage_b" / "full_s_adamw_base" / "weights" / "best.pt")
MODEL_ONNX = ROOT / "PANDUAN CHORD" / "outputs" / "guifir_benchmark" / "runtime" / "guifir_eval.onnx"

for path in (str(SOURCE), str(V2_SOURCE)):
    if path not in sys.path:
        sys.path.insert(0, path)

from auto_chord_overlay import AutoOverlay, FretLine, YoloPoseDetector, compatible, load_detector  # noqa: E402
from calibrated_overlay import (FretTouchDetector, UNIT_CORNERS,  # noqa: E402
                                calibrated_marks, calibration_transform)
from camera_guidance import CameraReadiness, framing_issue  # noqa: E402
from overlay_v2 import OverlayV2, V2Config, marks_for_grid_v2  # noqa: E402
from perspective_tracker import PerspectiveTracker  # noqa: E402


def load_v2_bundle() -> tuple[Path, V2Config, int]:
    """Muat bobot terbaik dan konfigurasi Pareto OverlayV2 yang terkunci."""
    cfg_data = json.loads(V2_CONFIG.read_text(encoding="utf-8")) if V2_CONFIG.is_file() else {}
    params = cfg_data.get("params") or {}
    cfg = V2Config(name=cfg_data.get("name", "v2_all_de2_r4"), **params)
    pt_path = V2_DEFAULT_PT
    imgsz = 640
    if V2_TUNING.is_file():
        tuning = json.loads(V2_TUNING.read_text(encoding="utf-8"))
        selected = tuning.get("selected_final_model") or {}
        if selected.get("best_pt"):
            candidate = ROOT / "PANDUAN CHORD" / selected["best_pt"]
            if candidate.is_file():
                pt_path = candidate
        imgsz = int(selected.get("imgsz") or (960 if "960" in selected.get("name", "") else 640))
    return pt_path, cfg, imgsz


class _TouchGuard:
    """Adapter ringan FretTouchDetector v2 dengan reset() kompatibel sesi web."""

    def __init__(self, enter_frames=1, exit_frames=3):
        self.enter_frames = enter_frames
        self.exit_frames = exit_frames
        self._detector = FretTouchDetector(enter_frames=enter_frames, exit_frames=exit_frames)

    def reset(self):
        self._detector = FretTouchDetector(enter_frames=self.enter_frames, exit_frames=self.exit_frames)

    def update(self, frame, corners, fingering, _now=None):
        return bool(self._detector.update(frame, corners, fingering))


class _WebFrameBridge:
    """Optical flow sekuensial untuk menjembatani jeda antarframe browser."""

    def __init__(self):
        self.gray = None
        self.grid = None
        self.saved_at = -1.0

    def reset(self):
        self.gray = self.grid = None
        self.saved_at = -1.0

    def predict(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.gray is None or self.grid is None or gray.shape != self.gray.shape:
            return None
        mask = np.zeros_like(gray)
        x, y, w, h = cv2.boundingRect(np.rint(self.grid).astype(np.int32))
        pad = max(18, round(0.35 * max(w, h)))
        cv2.rectangle(mask, (max(0, x - pad), max(0, y - pad)),
                      (min(gray.shape[1] - 1, x + w + pad), min(gray.shape[0] - 1, y + h + pad)), 255, -1)
        points = cv2.goodFeaturesToTrack(self.gray, 140, 0.008, 4, mask=mask, blockSize=3)
        if points is None or len(points) < 10:
            return None
        options = dict(winSize=(31, 31), maxLevel=4,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, 0.01))
        moved, status, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, points, None, **options)
        if moved is None or status is None:
            return None
        back, backward, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, moved, None, **options)
        if back is None or backward is None:
            return None
        good = (status.ravel().astype(bool) & backward.ravel().astype(bool)
                & np.isfinite(moved).all(axis=(1, 2))
                & (np.linalg.norm(back - points, axis=2).ravel() < 2.2))
        if good.sum() < 8:
            return None
        matrix, inliers = cv2.estimateAffinePartial2D(
            points[good, 0], moved[good, 0], method=cv2.RANSAC,
            ransacReprojThreshold=2.4, maxIters=400, confidence=0.99)
        if matrix is None or inliers is None or inliers.mean() < 0.58:
            return None
        scale = float(np.linalg.norm(matrix[0, :2]))
        if not 0.72 <= scale <= 1.38 or matrix[0, 0] < 0.94 * scale:
            return None
        corners = cv2.transform(self.grid.reshape(1, -1, 2), matrix)[0]
        before = abs(cv2.contourArea(self.grid[[0, 1, 3, 2]]))
        after = abs(cv2.contourArea(corners[[0, 1, 3, 2]]))
        if before < 1 or not 0.48 <= after / before <= 2.0:
            return None
        try:
            calibration_transform(corners, frame.shape)
        except ValueError:
            return None
        return corners.astype(np.float32)

    def commit(self, frame, grid):
        self.gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.grid = np.asarray(grid, dtype=np.float32).copy()
        self.saved_at = monotonic()


class _SharedPoseDetector:
    """Satu instance detektor YOLO-Pose v2 (.pt) atau fallback ONNX per proses."""

    _detector = None
    _error = None
    _last_debug: dict = {}
    _load_lock = threading.Lock()
    _infer_lock = threading.Lock()

    @classmethod
    def get(cls):
        if cls._detector is None and cls._error is None:
            with cls._load_lock:
                if cls._detector is None and cls._error is None:
                    try:
                        pt_path, _, imgsz = load_v2_bundle()
                        if pt_path.is_file():
                            try:
                                cls._detector = YoloPoseDetector(pt_path, imgsz=imgsz)
                                cls._last_debug = {"provider": f"YOLO Pose v2 ({cls._detector.device})", "imgsz": imgsz}
                                return cls._detector
                            except ImportError:
                                pass
                        if MODEL_ONNX.is_file():
                            cls._detector = load_detector(MODEL_ONNX)
                            cls._last_debug = dict(getattr(cls._detector, "last_debug", {}) or {"provider": "ONNX"})
                            return cls._detector
                        raise FileNotFoundError(f"Model v2 (.pt) atau ONNX tidak ditemukan: {pt_path}")
                    except (ImportError, OSError, RuntimeError, ValueError) as exc:
                        cls._error = str(exc)
        return cls._detector

    @classmethod
    def error(cls):
        return cls._error

    @classmethod
    def diagnostics(cls):
        detector = cls._detector
        if detector is not None and hasattr(detector, "last_debug"):
            return dict(detector.last_debug or {})
        return dict(cls._last_debug)

    def __call__(self, frame):
        detector = self.get()
        if detector is None:
            raise RuntimeError(self.error() or "Detektor nut/fret tidak tersedia")
        with self._infer_lock:
            nuts, frets = detector(frame)
            if hasattr(detector, "last_debug"):
                type(self)._last_debug = dict(detector.last_debug or {})
            else:
                type(self)._last_debug = {
                    "provider": f"YOLO Pose v2 ({getattr(detector, 'device', 'cpu')})",
                    "imgsz": getattr(detector, "imgsz", 640),
                    "raw_nut": len(nuts),
                    "raw_fret": len(frets),
                    "nut": len(nuts),
                    "fret": len(frets),
                }
            return nuts, frets


def _filter_false_nuts(nuts, frets):
    """Buang kandidat nut yang memiliki fret kuat di belakangnya (salah klasifikasi fret sebagai nut)."""
    if not nuts or not frets:
        return nuts
    centers = np.array([f.center for f in frets], dtype=np.float32)
    kept = []
    for nut in nuts:
        w = float(nut.width)
        if w < 8.0:
            continue
        across = nut.across / w
        normal = np.array([across[1], -across[0]], dtype=np.float32)
        offsets = centers - nut.center
        rough = offsets @ normal
        span = np.array([f.width for f in frets], dtype=np.float32) / w
        aligned = np.array([abs(float(f.across @ across)) / max(float(f.width), 1e-6) for f in frets]) > 0.72
        valid = aligned & (span > 0.50) & (span < 2.65)
        pos_cands = np.flatnonzero(valid & (rough > 0.15 * w))
        neg_cands = np.flatnonzero(valid & (rough < -0.15 * w))
        if len(pos_cands) < 3 and len(neg_cands) < 3:
            kept.append(nut)
            continue
        fret_sign = 1.0 if len(pos_cands) >= len(neg_cands) else -1.0
        fwd = np.flatnonzero(valid & (fret_sign * rough > 0.15 * w))
        if len(fwd) < 3:
            kept.append(nut)
            continue
        dirs = offsets[fwd] / np.maximum(np.linalg.norm(offsets[fwd], axis=1, keepdims=True), 1e-6)
        axis = np.median(dirs, axis=0)
        norm = float(np.linalg.norm(axis))
        if norm < 1e-6:
            kept.append(nut)
            continue
        axis = axis / norm
        along = offsets @ axis
        lateral = np.abs(offsets @ np.array([-axis[1], axis[0]], dtype=np.float32))
        corridor = valid & (lateral < (0.30 * w + 0.08 * np.abs(along)))
        behind_idx = np.flatnonzero(corridor & (along < -0.35 * w) & (along > -3.2 * w))
        # Di atas nut seharusnya hanya ada headstock, bukan kawat fret yang jelas.
        strong_behind = sum(1 for i in behind_idx if float(frets[int(i)].score) >= 0.35)
        if strong_behind >= 1 or len(behind_idx) >= 2:
            continue
        kept.append(nut)
    return kept


class _WebSafeDetector:
    """Membungkus detektor dengan filter anti-halu nut dan fallback rotasi untuk leher miring."""

    def __init__(self, base_detector):
        self.base = base_detector
        self.preferred_angle = None

    @staticmethod
    def _rotated_detect(detector, frame, angle):
        h, w = frame.shape[:2]
        center = ((w - 1) / 2.0, (h - 1) / 2.0)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        inv = cv2.invertAffineTransform(matrix)
        rotated = cv2.warpAffine(frame, matrix, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
        nuts, frets = detector(rotated)
        def unmap(lines):
            return [FretLine(cv2.transform(l.points.reshape(1, -1, 2), inv)[0], l.score) for l in lines]
        return unmap(nuts), unmap(frets)

    def __call__(self, frame):
        nuts, frets = self.base(frame)
        nuts = _filter_false_nuts(nuts, frets)
        if nuts and len(frets) >= 4:
            return nuts, frets
        # Rotasi hanya pada frame kamera penuh (bukan sub-crop kecil dari crop_refine).
        if min(frame.shape[:2]) >= 240:
            angles = ([self.preferred_angle] if self.preferred_angle in (-26, 26) else []) + [
                a for a in (-26, 26) if a != self.preferred_angle
            ]
            best = (nuts, frets)
            for angle in angles:
                rn, rf = self._rotated_detect(self.base, frame, angle)
                rn = _filter_false_nuts(rn, rf)
                if rn and len(rf) >= 4:
                    self.preferred_angle = angle
                    return rn, rf
                if len(rf) > len(best[1]):
                    best = (rn, rf)
            return best
        return nuts, frets


class GuideSession:
    """Pelacakan OverlayV2 (otomatis) dan kalibrasi manual 4 titik, terisolasi per tab."""

    def __init__(self, *, automatic=True, detector=None, hand_guard=True, hide_on_touch=True):
        self.automatic_enabled = automatic
        self._owns_shared_detector = (detector is None and automatic)
        self.detector = (None if detector is False else detector
                         if detector is not None else (_SharedPoseDetector() if automatic else None))
        self.hand_guard_enabled = hand_guard
        self.hide_on_touch = hide_on_touch
        self.hand_guard = None
        self.hand_guard_error = None
        self.auto = None
        self.manual = None
        self.mode = "auto" if automatic else "manual"
        self.frame = 0
        self.bridge = _WebFrameBridge()
        self.readiness = CameraReadiness()
        self.last_grid = None
        self.last_grid_at = -1.0
        self.last_points = None
        self.last_tau = 0.0
        self._pending_grid = None
        try:
            _, cfg, _ = load_v2_bundle()
            # Webcam 480p rentan salah tebak indeks tanpa nut; wajibkan nut terverifikasi.
            self.v2_cfg = replace(cfg, nutless_fallback=False)
        except Exception:
            self.v2_cfg = V2Config(name="v2_all_de2_r4", nutless_fallback=False, detect_every=2, refresh_every=4)

    def _new_auto(self):
        if self.detector is None:
            return None
        wrapped = _WebSafeDetector(self.detector) if self._owns_shared_detector else self.detector
        return OverlayV2(wrapped, cfg=self.v2_cfg)

    def _set_mode(self, mode):
        if mode not in {"auto", "manual"}:
            raise ValueError("Mode panduan harus auto atau manual")
        if mode == "auto" and not self.automatic_enabled:
            mode = "manual"
        if mode != self.mode:
            self.mode = mode
            self.manual = None
            self.auto = self._new_auto() if mode == "auto" else None
            self._reset_guard()

    def _reset_guard(self):
        self.bridge.reset()
        self.readiness = CameraReadiness()
        self.last_grid = None
        self.last_grid_at = -1.0
        self.last_points = None
        self.last_tau = 0.0
        self._pending_grid = None
        if self.hand_guard is not None and hasattr(self.hand_guard, "reset"):
            self.hand_guard.reset()

    def _guard(self):
        if not self.hand_guard_enabled or self.hand_guard_error is not None:
            return None
        if self.hand_guard is None:
            self.hand_guard = _TouchGuard(enter_frames=1, exit_frames=3)
        return self.hand_guard

    @staticmethod
    def _frame(image):
        rgb = np.asarray(image.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    @staticmethod
    def _fingering(shape):
        return tuple((item["string"], item["fret"], item["finger"])
                     for item in shape["strings"] if item["state"] == "pressed")

    def _manual_grid(self, frame, corners):
        height, width = frame.shape[:2]
        if corners is not None:
            self.manual = None
            self._reset_guard()
            points = np.asarray(corners, dtype=np.float32)
            if (points.shape != (4, 2) or not np.isfinite(points).all()
                    or (points <= 0).any() or (points >= 1).any()):
                raise ValueError("Kalibrasi membutuhkan empat titik valid di dalam gambar")
            points *= (width, height)
            calibration_transform(points, frame.shape)
            try:
                self.manual = PerspectiveTracker(frame, points, allow_single_anchor=True,
                                                 single_anchor_grace=12)
            except ValueError as exc:
                return None, str(exc) + " Klik Kalibrasi Ulang.", 0.0
            return points, "Kalibrasi manual aktif; titik mengikuti leher gitar.", 0.0
        if self.manual is None:
            return None, "Klik Kalibrasi 4 Titik, atau kembali ke Mode Otomatis.", 0.0
        grid = self.manual.update(frame)
        if grid is None:
            return None, "Pelacakan sementara hilang. Kembalikan gitar ke posisi terakhir atau kalibrasi ulang.", 0.0
        return grid, "Kalibrasi manual aktif; titik mengikuti leher gitar.", 0.0

    def _automatic_grid(self, frame, fingering):
        if self.auto is None:
            try:
                self.auto = self._new_auto()
            except RuntimeError as exc:
                return None, f"Deteksi otomatis tidak tersedia: {exc}. Gunakan Kalibrasi 4 Titik.", 0.0
        if self.auto is None:
            error = _SharedPoseDetector.error()
            detail = f": {error}" if error else ""
            return None, f"Deteksi otomatis tidak tersedia{detail}. Gunakan Kalibrasi 4 Titik.", 0.0
        try:
            if hasattr(self.auto, "update_grid"):
                grid, status = self.auto.update_grid(frame)
                return grid, status, 0.0
            self.auto.fingering = fingering
            _, grid = self.auto.update(frame)
            tau = float(getattr(self.auto, "tau", 0.0))
            reason = getattr(self.auto, "last_reason", "")
            if grid is not None:
                if self._owns_shared_detector and self.last_grid is None:
                    # Hindari salah kunci sesaat: butuh 2 frame konsisten saat baru mengunci.
                    if self._pending_grid is None or not compatible(self._pending_grid, grid):
                        self._pending_grid = np.asarray(grid, dtype=np.float32).copy()
                        return None, "Memverifikasi posisi nut dan fret (tahan gitar sebentar)…", tau
                    self._pending_grid = None
                if reason == "ok_nutless":
                    return grid, "Panduan v2 aktif (pelacakan fret tanpa nut).", tau
                return grid, "Panduan v2 aktif (YOLO Pose + taper homography).", tau
            self._pending_grid = None
            debug = _SharedPoseDetector.diagnostics()
            nuts, frets = debug.get("nut"), debug.get("fret")
            if nuts == 0 and frets == 0:
                status = "YOLO v2 belum melihat nut/fret. Pastikan nut + sedikit headstock masuk frame dan tambah cahaya."
            elif nuts == 0:
                status = "Nut belum terlihat jelas. Pastikan nut putih + sedikit headstock masuk frame, atau gunakan Kalibrasi 4 Titik."
            elif frets is not None and frets < 4:
                status = f"YOLO v2 melihat {nuts or 0} nut dan {frets} fret; tampilkan minimal 4 kawat fret."
            else:
                status = "Menunggu posisi fretboard stabil untuk mengunci overlay v2."
            return None, status, tau
        except RuntimeError as exc:
            self.auto = None
            self.detector = None
            return None, f"Deteksi otomatis tidak tersedia: {exc}. Gunakan Kalibrasi 4 Titik.", 0.0

    def process(self, image: Image.Image, label: str, corners=None, mode="auto",
                hide_on_touch: bool | None = None) -> dict:
        started = perf_counter()
        shape = chord(label)
        frame = self._frame(image)
        height, width = frame.shape[:2]
        self.frame += 1
        should_hide = self.hide_on_touch if hide_on_touch is None else bool(hide_on_touch)

        if corners is not None:
            mode = "manual"
        self._set_mode(mode)
        fingering = self._fingering(shape)
        bridged = self.bridge.predict(frame) if corners is None else None
        tracking_started = perf_counter()
        if self.mode == "auto":
            grid, status, tau = self._automatic_grid(frame, fingering)
        else:
            grid, status, tau = self._manual_grid(frame, corners)
        tracking_ms = (perf_counter() - tracking_started) * 1000

        recovery = False
        if grid is None:
            if bridged is not None:
                grid = bridged
                tau = self.last_tau
                recovery = True
                status = "Mengikuti gerakan antarframe sambil memulihkan verifikasi."
            elif (self.last_grid is not None and monotonic() - self.last_grid_at <= 0.32
                  and np.std(frame) >= 8.0):
                grid = self.last_grid.copy()
                tau = self.last_tau
                recovery = True
                status = "Panduan ditahan singkat sambil mencari posisi kembali."
            else:
                level, hint = self.readiness.update(monotonic(), status)
                return self._waiting(label, hint or status, started=started, tracking_ms=tracking_ms,
                                     reason="tracking_lost", readiness=level)

        self.bridge.commit(frame, grid)
        self.last_tau = tau

        if self.mode == "auto":
            marks = marks_for_grid_v2(grid, fingering, tau=tau, direct_taper=True)
        else:
            marks = calibrated_marks(cv2.getPerspectiveTransform(UNIT_CORNERS, np.float32(grid)), fingering)
        issue = framing_issue(frame.shape, grid, marks)
        if issue is not None:
            level, hint = self.readiness.update(monotonic(), issue)
            return self._waiting(label, hint or issue, started=started, tracking_ms=tracking_ms,
                                 reason="unsafe_framing", readiness=level)

        guard_started = perf_counter()
        touching = False
        guard = self._guard() if self.mode == "auto" else None
        if guard is not None:
            touching = bool(guard.update(frame, grid, fingering, monotonic()))
        level, hint = self.readiness.update(monotonic(), None, touching=touching)

        norm_corners = (np.asarray(grid) / (width, height)).tolist()
        if touching and should_hide:
            return self._waiting(
                label,
                "Jari menyentuh fret — panduan disembunyikan sementara.",
                started=started,
                tracking_ms=tracking_ms,
                guard_ms=(perf_counter() - guard_started) * 1000,
                reason="playing_area_blocked",
                readiness=level,
                touching=True,
                corners=norm_corners,
            )

        if recovery:
            active_status = status
        elif touching:
            active_status = "Jari terdeteksi di area fret — siap digenjreng."
        elif self.mode == "auto":
            active_status = status
        else:
            active_status = "Panduan aktif (kalibrasi manual + optical flow)."

        result = {
            "type": "guide",
            "chord": label,
            "registered": True,
            "mode": self.mode,
            "status": active_status,
            "automatic_available": self.detector is not None,
            "reason": "recovery" if recovery else "ready",
            "verification": "taper_v2" if self.mode == "auto" else "geometry",
            "readiness": level,
            "hint": hint,
            "touching": touching,
            "tau": round(float(tau), 4),
            "detector": _SharedPoseDetector.diagnostics(),
            "corners": norm_corners,
            "points": [{"string": string, "fret": fret, "finger": finger,
                        "x": float(x / width), "y": float(y / height)}
                       for (string, fret, finger), (x, y) in zip(fingering, marks)],
        }
        self.last_grid = np.asarray(grid, dtype=np.float32).copy()
        self.last_grid_at = monotonic()
        self.last_points = result["points"]
        result["timing_ms"] = self._timing(started, tracking_ms,
                                             (perf_counter() - guard_started) * 1000)
        return result

    @staticmethod
    def _timing(started, tracking_ms=0.0, guard_ms=0.0):
        return {"total": round((perf_counter() - started) * 1000, 1),
                "tracking": round(tracking_ms, 1), "guard": round(guard_ms, 1)}

    def _waiting(self, label, message, *, started=None, tracking_ms=0.0, guard_ms=0.0,
                 reason="waiting", readiness="checking", touching=False, corners=None):
        result = {
            "type": "guide",
            "chord": label,
            "registered": False,
            "mode": self.mode,
            "automatic_available": self.detector is not None,
            "status": message,
            "reason": reason,
            "readiness": readiness,
            "touching": touching,
            "detector": _SharedPoseDetector.diagnostics(),
            "corners": corners or [],
            "points": [],
        }
        if started is not None:
            result["timing_ms"] = self._timing(started, tracking_ms, guard_ms)
        return result
