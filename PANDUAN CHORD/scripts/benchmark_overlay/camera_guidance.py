"""Transient camera guidance for the live preview; no constraints on camera angle."""

import cv2
import numpy as np


class CameraReadiness:
    def __init__(self):
        self.level = "checking"
        self._good_since = None
        self._bad_since = None
        self._hint = None

    def update(self, now, issue, *, touching=False):
        if touching:
            self.level = "playing"
            self._good_since = self._bad_since = None
            return self.level, "Angkat jari sampai senar terlihat untuk melihat panduan."
        if issue is None:
            self._bad_since = None
            if self._good_since is None:
                self._good_since = now
            self.level = "ready" if now - self._good_since >= 0.12 else "checking"
            self._hint = None
        else:
            self._good_since = None
            if self._bad_since is None:
                self._bad_since = now
            self.level = "adjust" if now - self._bad_since >= .90 else "checking"
            self._hint = issue
        if self.level == "ready":
            return self.level, ""
        if issue is None:
            return self.level, "Tahan gitar sebentar."
        return self.level, self._hint or issue


def framing_issue(shape, corners, marks):
    """Check visibility and usable scale, independent of the guitar's location and angle."""
    if corners is None or marks is None:
        return "Arahkan kamera ke nut dan fret yang dipakai."
    height, width = shape[:2]
    visible = np.vstack((corners, marks))
    if not np.isfinite(visible).all():
        return "Tahan gitar sebentar agar fret terlihat jelas."
    if (visible < 0).any() or (visible >= (width, height)).any():
        return "Geser gitar agar nut dan fret yang dipakai masuk gambar."
    at_ends = corners[1::2] - corners[::2]
    if np.linalg.norm(at_ends, axis=1).min() < max(14, 0.035 * min(width, height)):
        return "Dekatkan gitar sedikit agar senarnya terlihat jelas."
    return None


_STYLES = {
    "checking": ("Mengecek kamera", (70, 206, 255)),
    "ready": ("Posisi senar dan fret terverifikasi", (103, 218, 131)),
    "playing": ("Sedang bermain / area tertutup", (218, 181, 106)),
    "adjust": ("Sesuaikan kamera", (105, 117, 249)),
}


def render_preview(frame, level, hint):
    """Put camera status outside the picture so it can stay visible during a press."""
    height, width = frame.shape[:2]
    padding, header = 3, 60
    canvas = np.full((height + header + padding, width + 2 * padding, 3), (25, 25, 27), dtype=np.uint8)
    title, color = _STYLES[level]
    cv2.rectangle(canvas, (0, header - padding), (canvas.shape[1] - 1, canvas.shape[0] - 1), color, -1)
    canvas[header:header + height, padding:padding + width] = frame
    cv2.circle(canvas, (17, 19), 4, color, -1, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, title, (28, 24), font, 0.57, color, 1, cv2.LINE_AA)
    if hint:
        label_width = cv2.getTextSize(hint, font, 0.48, 1)[0][0]
        scale = 0.48 * min(1.0, max(1, width - 38) / max(1, label_width))
        cv2.putText(canvas, hint, (28, 46), font, scale, (231, 231, 233), 1, cv2.LINE_AA)
    return canvas
