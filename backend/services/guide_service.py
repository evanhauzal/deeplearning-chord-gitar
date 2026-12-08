"""Panduan kamera: geometri dan optical-flow asli PANDUAN CHORD, per koneksi."""
import sys
import cv2
import numpy as np
from PIL import Image

from backend.services.fret_service import ROOT, chord

# Modul sumber saling mengimpor dari direktorinya sendiri; jangan pindahkan arsip
# atau bobot ONNX (mode manual ini tidak mengharuskan onnxruntime).
SOURCE = ROOT / "PANDUAN CHORD" / "scripts" / "benchmark_overlay"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from calibrated_overlay import UNIT_CORNERS, calibrated_marks, calibration_transform  # noqa: E402
from camera_guidance import framing_issue  # noqa: E402
from perspective_tracker import PerspectiveTracker  # noqa: E402


class GuideSession:
    """Setiap tab memiliki kalibrasi/tracker sendiri; jangan gunakan titik lama saat hilang."""

    def __init__(self):
        self.tracker = None

    def process(self, image: Image.Image, label: str, corners=None) -> dict:
        shape = chord(label)
        rgb = np.asarray(image.convert("RGB"))
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        height, width = frame.shape[:2]
        if corners is not None:
            # Kalibrasi gagal tidak boleh melanjutkan overlay dari posisi lama.
            self.tracker = None
            points = np.asarray(corners, dtype=np.float32)
            if points.shape != (4, 2) or not np.isfinite(points).all() or (points < 0).any() or (points >= 1).any():
                raise ValueError("Kalibrasi membutuhkan empat titik valid di dalam gambar")
            points *= (width, height)
            # Validasi urutan, bentuk quadrilateral, ukuran, dan batas frame
            # memakai kode sumber sebelum menyimpan tracker.
            calibration_transform(points, frame.shape)
            try:
                self.tracker = PerspectiveTracker(frame, points)
            except ValueError as exc:
                return self._waiting(label, str(exc) + " Klik Kalibrasi Ulang.")
            grid = points
        elif self.tracker is not None:
            grid = self.tracker.update(frame)
            if grid is None:
                self.tracker = None
                return self._waiting(label, "Leher gitar tidak terlacak. Klik Kalibrasi Ulang.")
        else:
            return self._waiting(label, "Arahkan kamera ke leher gitar, lalu tandai empat titik kalibrasi.")

        fingering = tuple((s["string"], s["fret"], s["finger"])
                          for s in shape["strings"] if s["state"] == "pressed")
        marks = calibrated_marks(cv2.getPerspectiveTransform(UNIT_CORNERS, np.float32(grid)), fingering)
        issue = framing_issue(frame.shape, grid, marks)
        if issue is not None:
            return self._waiting(label, issue + " Klik Kalibrasi Ulang bila perlu.")
        return {
            "type": "guide", "chord": label, "registered": True,
            "status": "Titik jari mengikuti leher gitar (perkiraan kalibrasi).",
            "corners": (np.asarray(grid) / (width, height)).tolist(),
            "points": [{"string": string, "fret": fret, "finger": finger,
                        "x": float(x / width), "y": float(y / height)}
                       for (string, fret, finger), (x, y) in zip(fingering, marks)],
        }

    @staticmethod
    def _waiting(label, message):
        return {"type": "guide", "chord": label, "registered": False,
                "status": message, "corners": [], "points": []}
