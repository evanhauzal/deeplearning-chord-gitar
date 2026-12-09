import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app
from backend.services.guide_service import GuideSession


@pytest.fixture
def neck_image():
    # Tekstur di kedua sisi fret membuat fitur optical-flow dapat dilacak.
    image = np.random.default_rng(83).integers(38, 220, (360, 480, 3), dtype=np.uint8)
    corners = [[150 / 480, 90 / 360], [150 / 480, 265 / 360],
               [340 / 480, 90 / 360], [340 / 480, 265 / 360]]
    return Image.fromarray(image), corners


def test_guide_projection_and_tracking(neck_image):
    frame, corners = neck_image
    guide = GuideSession(automatic=False, hand_guard=False)
    assert not guide.process(frame, "C_maj", mode="manual")["registered"]
    result = guide.process(frame, "C_maj", corners, mode="manual")
    assert result["registered"] and len(result["points"]) == 3
    assert [(p["string"], p["fret"], p["finger"]) for p in result["points"]] == [(5, 3, 3), (4, 2, 2), (2, 1, 1)]
    assert all(0 < p["x"] < 1 and 0 < p["y"] < 1 for p in result["points"])
    shifted = Image.fromarray(np.roll(np.asarray(frame), 3, axis=1))
    moved = guide.process(shifted, "C_maj", mode="manual")
    assert moved["registered"]
    assert abs((moved["points"][0]["x"] - result["points"][0]["x"]) * 480 - 3) < 1
    assert guide.process(shifted, "A_min", mode="manual")["registered"]  # chord boleh berubah tanpa kalibrasi ulang
    blank = Image.fromarray(np.zeros_like(np.asarray(frame)))
    assert not guide.process(blank, "A_min", mode="manual")["registered"]
    assert guide.manual is not None  # kegagalan sesaat tidak membuang reference frame
    assert guide.process(shifted, "A_min", mode="manual")["registered"]
    with pytest.raises(ValueError):
        guide.process(frame, "C_maj", [[0, 0]] * 4)
    assert not guide.process(frame, "C_maj", mode="manual")["registered"]  # kalibrasi invalid membuang overlay lama


def test_websocket_guide_requires_calibration_and_rejects_invalid(neck_image):
    frame, corners = neck_image
    out = io.BytesIO()
    frame.save(out, format="JPEG")
    with TestClient(app).websocket_connect("/ws/fret-guide") as ws:
        message = {"type": "frame", "mode": "manual", "chord": "C_maj",
                   "image": base64.b64encode(out.getvalue()).decode()}
        ws.send_json(message)
        assert ws.receive_json()["registered"] is False
        ws.send_json({**message, "corners": [[0, 0]] * 4})
        result = ws.receive_json()
        assert result["registered"] is False and "Kalibrasi gagal" in result["status"]
        ws.send_json({**message, "corners": corners})
        result = ws.receive_json()
        # Guard asli menunggu beberapa frame fretboard bersih sebelum menampilkan titik.
        for _ in range(4):
            if result["registered"]:
                break
            ws.send_json(message)
            result = ws.receive_json()
        assert result["registered"] is True and len(result["points"]) == 3
        ws.send_json({**message, "chord": "A_min"})
        assert ws.receive_json()["registered"] is True


def test_automatic_mode_without_detector_gives_manual_fallback(neck_image):
    frame, _ = neck_image
    guide = GuideSession(automatic=True, detector=False, hand_guard=False)
    result = guide.process(frame, "C_maj", mode="auto")
    assert result["registered"] is False
    assert result["mode"] == "auto"
    assert "Kalibrasi 4 Titik" in result["status"]


def test_auto_lock_is_visible_while_pixel_verification_recovers(neck_image):
    frame, corners = neck_image

    class LockedAuto:
        tracker = None  # YOLO grid tetap berguna ketika tracker sumber gagal dibuat.
        evidence = None

        def update_grid(self, _frame):
            return np.float32(corners) * (480, 360), "Posisi leher gitar ditemukan"

    guide = GuideSession(automatic=True, detector=False, hand_guard=False)
    guide.detector = object()
    guide.auto = LockedAuto()
    result = guide.process(frame, "C_maj", mode="auto")
    assert result["registered"] is True
    assert result["verification"] == "geometry"
    assert result["reason"] == "ready"
    assert result["timing_ms"]["total"] >= 0


def test_manual_mode_is_not_hidden_by_playing_area_guard(neck_image):
    frame, corners = neck_image

    class BlockingGuard:
        def reset(self):
            pass

        def update(self, *_args):
            raise AssertionError("manual mode must not call PlayingAreaGuard")

    guide = GuideSession(automatic=False, hand_guard=True)
    guide.hand_guard = BlockingGuard()
    result = guide.process(frame, "C_maj", corners, mode="manual")
    assert result["registered"] is True


def test_web_frame_bridge_tracks_motion_when_keyframe_tracker_misses(neck_image):
    frame, corners = neck_image
    guide = GuideSession(automatic=False, hand_guard=False)
    initial = guide.process(frame, "C_maj", corners, mode="manual")
    guide.manual.update = lambda _frame: None
    shifted = Image.fromarray(np.roll(np.asarray(frame), 12, axis=1))
    recovered = guide.process(shifted, "C_maj", mode="manual")
    assert recovered["registered"] is True
    assert recovered["reason"] == "recovery"
    movement = (recovered["points"][0]["x"] - initial["points"][0]["x"]) * 480
    assert abs(movement - 12) < 2
