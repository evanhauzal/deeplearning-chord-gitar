"""Panduan kamera web yang memakai detektor, geometri, dan tracker PANDUAN CHORD."""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from time import monotonic, perf_counter

import cv2
import numpy as np
from PIL import Image

from backend.services.fret_service import ROOT, chord

# Modul sumber saling mengimpor dari direktorinya sendiri. Model dan kode asli
# tetap berada di PANDUAN CHORD; service ini hanya menjadi adapter untuk web.
SOURCE = ROOT / "PANDUAN CHORD" / "scripts" / "benchmark_overlay"
MODEL = ROOT / "PANDUAN CHORD" / "outputs" / "guifir_benchmark" / "runtime" / "guifir_eval.onnx"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from auto_chord_overlay import AutoOverlay, load_detector  # noqa: E402
from calibrated_overlay import UNIT_CORNERS, calibrated_marks, calibration_transform  # noqa: E402
from camera_guidance import framing_issue  # noqa: E402
from fret_geometry import WireMotion, inspect_targets, measured_wires  # noqa: E402
from perspective_tracker import PerspectiveTracker  # noqa: E402
from playing_area import PlayingAreaGuard  # noqa: E402


class _WebFrameBridge:
    """Sequential optical flow for the wider gaps between browser frames.

    The source tracker intentionally verifies against calibration/keyframes. This
    lightweight bridge only accepts a constrained similarity transform, so a
    small translation or zoom can reach the next verified frame without keeping
    a flipped/collapsed grid alive.
    """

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
    """Satu ONNX session per proses; inferensi diserialkan agar aman antartab."""

    _detector = None
    _error = None
    _load_lock = threading.Lock()
    _infer_lock = threading.Lock()

    @classmethod
    def get(cls):
        if cls._detector is None and cls._error is None:
            with cls._load_lock:
                if cls._detector is None and cls._error is None:
                    try:
                        if not MODEL.is_file():
                            raise FileNotFoundError(f"Model tidak ditemukan: {MODEL}")
                        cls._detector = load_detector(MODEL)
                    except (ImportError, OSError, RuntimeError, ValueError) as exc:
                        cls._error = str(exc)
        return cls._detector

    @classmethod
    def error(cls):
        return cls._error

    @classmethod
    def diagnostics(cls):
        detector = cls._detector
        return dict(getattr(detector, "last_debug", {}) or {})

    def __call__(self, frame):
        detector = self.get()
        if detector is None:
            raise RuntimeError(self.error() or "Detektor nut/fret tidak tersedia")
        with self._infer_lock:
            return detector(frame)


class GuideSession:
    """Kalibrasi, deteksi ulang, dan tracker dipisahkan untuk setiap tab browser."""

    def __init__(self, *, automatic=True, detector=None, hand_guard=True):
        self.automatic_enabled = automatic
        self.detector = (None if detector is False else detector
                         if detector is not None else (_SharedPoseDetector() if automatic else None))
        self.hand_guard_enabled = hand_guard
        self.hand_guard = None
        self.hand_guard_error = None
        self.auto = None
        self.manual = None
        self.mode = "auto" if automatic else "manual"
        self.frame = 0
        self.observation = None
        self.wire_motion = None
        self.observed_at = -1.0
        self.bridge = _WebFrameBridge()
        self.last_grid = None
        self.last_grid_at = -1.0
        self.last_points = None

    def _new_auto(self):
        if self.detector is None:
            return None
        # Deteksi lebih sering daripada desktop karena browser mengirim frame
        # lebih sedikit; tracker tetap menangani frame di antaranya.
        return AutoOverlay(self.detector, detect_every=4, refresh_every=16)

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
        self.observation = None
        self.wire_motion = None
        self.observed_at = -1.0
        self.bridge.reset()
        self.last_grid = None
        self.last_grid_at = -1.0
        self.last_points = None
        if self.hand_guard is not None:
            self.hand_guard.reset()

    def _guard(self):
        if not self.hand_guard_enabled or self.hand_guard_error is not None:
            return None
        if self.hand_guard is None:
            try:
                self.hand_guard = PlayingAreaGuard()
            except (ImportError, OSError, RuntimeError, cv2.error) as exc:
                # Panduan tetap berfungsi jika model tangan tidak dapat dimuat.
                self.hand_guard_error = str(exc)
                return None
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
            # Kalibrasi baru yang invalid tidak boleh mempertahankan posisi lama.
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
                return None, str(exc) + " Klik Kalibrasi Ulang."
            return points, "Kalibrasi manual aktif; titik mengikuti leher gitar."
        if self.manual is None:
            return None, "Klik Kalibrasi 4 Titik, atau kembali ke Mode Otomatis."
        grid = self.manual.update(frame)
        if grid is None:
            # Jangan hapus tracker: reference frame dapat menemukan gitar kembali
            # pada frame berikutnya, sama seperti program desktop asli.
            return None, "Pelacakan sementara hilang. Kembalikan gitar ke posisi terakhir atau kalibrasi ulang."
        return grid, "Kalibrasi manual aktif; titik mengikuti leher gitar."

    def _automatic_grid(self, frame):
        if self.auto is None:
            try:
                self.auto = self._new_auto()
            except RuntimeError as exc:
                return None, f"Deteksi otomatis tidak tersedia: {exc}. Gunakan Kalibrasi 4 Titik."
        if self.auto is None:
            error = _SharedPoseDetector.error()
            detail = f": {error}" if error else ""
            return None, f"Deteksi otomatis tidak tersedia{detail}. Gunakan Kalibrasi 4 Titik."
        try:
            grid, status = self.auto.update_grid(frame)
            if grid is None:
                debug = _SharedPoseDetector.diagnostics()
                nuts, frets = debug.get("nut"), debug.get("fret")
                raw_nuts, raw_frets = debug.get("raw_nut"), debug.get("raw_fret")
                if nuts == 0 and frets == 0:
                    if raw_nuts or raw_frets:
                        status = (f"YOLO melihat {raw_nuts or 0} kandidat nut dan {raw_frets or 0} fret, "
                                  "tetapi keypoint belum cukup jelas. Dekatkan nut dan kurangi pantulan cahaya.")
                    else:
                        status = "YOLO belum melihat nut/fret. Dekatkan leher gitar dan tampilkan nut sampai fret keempat."
                elif nuts is not None and frets is not None:
                    status = (f"YOLO mendeteksi {nuts} nut dan {frets} fret; belum cukup konsisten "
                              "untuk membentuk grid. Tahan gitar sebentar.")
            return grid, status
        except RuntimeError as exc:
            # onnxruntime belum terpasang/model gagal dibuka: manual tetap tersedia.
            self.auto = None
            self.detector = None
            return None, f"Deteksi otomatis tidak tersedia: {exc}. Gunakan Kalibrasi 4 Titik."

    def process(self, image: Image.Image, label: str, corners=None, mode="auto") -> dict:
        started = perf_counter()
        shape = chord(label)
        frame = self._frame(image)
        height, width = frame.shape[:2]
        self.frame += 1

        if corners is not None:
            mode = "manual"
        self._set_mode(mode)
        bridged = self.bridge.predict(frame) if corners is None else None
        tracking_started = perf_counter()
        if self.mode == "auto":
            grid, status = self._automatic_grid(frame)
        else:
            grid, status = self._manual_grid(frame, corners)
        tracking_ms = (perf_counter() - tracking_started) * 1000
        recovery = False
        if grid is None:
            # A browser frame can be much farther apart than camera frames in the
            # desktop loop. Use sequential motion only for a short, textured gap.
            if bridged is not None:
                grid = bridged
                recovery = True
                status = "Mengikuti gerakan antarfame sambil memulihkan verifikasi."
            elif (self.last_grid is not None and monotonic() - self.last_grid_at <= 0.32
                  and np.std(frame) >= 8.0):
                grid = self.last_grid.copy()
                recovery = True
                status = "Panduan ditahan singkat sambil mencari posisi kembali."
            else:
                return self._waiting(label, status, started=started, tracking_ms=tracking_ms,
                                     reason="tracking_lost")

        self.bridge.commit(frame, grid)

        fingering = self._fingering(shape)
        marks = calibrated_marks(cv2.getPerspectiveTransform(UNIT_CORNERS, np.float32(grid)), fingering)
        issue = framing_issue(frame.shape, grid, marks)
        if issue is not None:
            return self._waiting(label, issue, started=started, tracking_ms=tracking_ms,
                                 reason="unsafe_framing")

        verification = "geometry"
        if self.mode == "auto":
            # Jalur desktop memverifikasi kawat fret dan enam senar pada piksel,
            # bukan hanya mempercayai quadrilateral hasil detektor.
            now = monotonic()
            fresh = self.auto.evidence if self.auto is not None else None
            measured_grid = grid
            if fresh is not None:
                if fresh.lines is None:
                    self.observation = None
                else:
                    self.observation = measured_wires(
                        grid, *fresh.lines, anchor=fresh.anchor,
                        corroborated=fresh.corroborated and fresh.corners is not None,
                    )
                    self.observed_at = now
                    self.wire_motion = WireMotion(frame, grid, self.observation)
            if now - self.observed_at > 0.75:
                self.observation = None
            if fresh is None and self.observation is not None and self.wire_motion is not None:
                measured_grid = self.wire_motion.follow(
                    frame, grid, max((fret for _, fret, _ in fingering), default=4))
            inspected, issue = inspect_targets(frame, measured_grid, self.observation, fingering)
            if inspected is not None:
                marks = inspected
                verification = "pixel"
            # A non-null automatic grid has already passed AutoOverlay's
            # two-frame compatibility check. It remains useful even when the
            # source keyframe tracker could not initialize; the web frame bridge
            # can carry it until the next detector re-lock.

        guard_started = perf_counter()
        # Manual calibration is an explicit trusted grid. Surface/hand changes
        # must not make its teaching markers disappear; framing and geometric
        # validation above still reject unsafe positions.
        guard = self._guard() if self.mode == "auto" else None
        if guard is not None and guard.update(frame, grid, fingering, monotonic()):
            return self._waiting(
                label, "Area fret tertutup atau belum stabil. Angkat tangan sebentar agar panduan muncul.",
                started=started, tracking_ms=tracking_ms,
                guard_ms=(perf_counter() - guard_started) * 1000, reason="playing_area_blocked")

        source = "YOLO Pose + optical flow" if self.mode == "auto" else "kalibrasi manual + optical flow"
        if recovery:
            active_status = status
        elif self.mode == "auto" and verification == "geometry":
            active_status = "Panduan aktif; YOLO terkunci, verifikasi senar sedang diperbarui."
        else:
            active_status = f"Panduan aktif ({source})."
        result = {
            "type": "guide", "chord": label, "registered": True, "mode": self.mode,
            "status": active_status, "automatic_available": self.detector is not None,
            "reason": "recovery" if recovery else "ready", "verification": verification,
            "detector": _SharedPoseDetector.diagnostics(),
            "corners": (np.asarray(grid) / (width, height)).tolist(),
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
                 reason="waiting"):
        result = {"type": "guide", "chord": label, "registered": False, "mode": self.mode,
                "automatic_available": self.detector is not None,
                "status": message, "reason": reason, "detector": _SharedPoseDetector.diagnostics(),
                "corners": [], "points": []}
        if started is not None:
            result["timing_ms"] = self._timing(started, tracking_ms, guard_ms)
        return result
