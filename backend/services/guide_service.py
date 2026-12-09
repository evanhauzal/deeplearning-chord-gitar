"""Panduan kamera web yang memakai detektor, geometri, dan tracker PANDUAN CHORD."""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from time import monotonic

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
            self._reset_guard()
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
            return self.auto.update_grid(frame)
        except RuntimeError as exc:
            # onnxruntime belum terpasang/model gagal dibuka: manual tetap tersedia.
            self.auto = None
            self.detector = None
            return None, f"Deteksi otomatis tidak tersedia: {exc}. Gunakan Kalibrasi 4 Titik."

    def process(self, image: Image.Image, label: str, corners=None, mode="auto") -> dict:
        shape = chord(label)
        frame = self._frame(image)
        height, width = frame.shape[:2]
        self.frame += 1

        if corners is not None:
            mode = "manual"
        self._set_mode(mode)
        if self.mode == "auto":
            grid, status = self._automatic_grid(frame)
        else:
            grid, status = self._manual_grid(frame, corners)
        if grid is None:
            return self._waiting(label, status)

        fingering = self._fingering(shape)
        marks = calibrated_marks(cv2.getPerspectiveTransform(UNIT_CORNERS, np.float32(grid)), fingering)
        issue = framing_issue(frame.shape, grid, marks)
        if issue is not None:
            return self._waiting(label, issue)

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
            marks, issue = inspect_targets(frame, measured_grid, self.observation, fingering)
            if issue is not None:
                return self._waiting(label, issue)

        guard = self._guard()
        if guard is not None and guard.update(frame, grid, fingering, monotonic()):
            return self._waiting(label, "Area fret tertutup atau belum stabil. Angkat tangan sebentar agar panduan muncul.")

        source = "YOLO Pose + optical flow" if self.mode == "auto" else "kalibrasi manual + optical flow"
        return {
            "type": "guide", "chord": label, "registered": True, "mode": self.mode,
            "status": f"Panduan aktif ({source}).", "automatic_available": self.detector is not None,
            "corners": (np.asarray(grid) / (width, height)).tolist(),
            "points": [{"string": string, "fret": fret, "finger": finger,
                        "x": float(x / width), "y": float(y / height)}
                       for (string, fret, finger), (x, y) in zip(fingering, marks)],
        }

    def _waiting(self, label, message):
        return {"type": "guide", "chord": label, "registered": False, "mode": self.mode,
                "automatic_available": self.detector is not None,
                "status": message, "corners": [], "points": []}
