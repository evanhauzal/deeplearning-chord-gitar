import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app
from backend.services.guide_service import FretLine, GuideSession, _filter_false_nuts
from backend.services.multimodal_service import SAMPLE_RATE

client = TestClient(app)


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
    with client.websocket_connect("/ws/fret-guide") as ws:
        message = {"type": "frame", "mode": "manual", "chord": "C_maj",
                   "image": base64.b64encode(out.getvalue()).decode()}
        ws.send_json(message)
        assert ws.receive_json()["registered"] is False
        ws.send_json({**message, "corners": [[0, 0]] * 4})
        result = ws.receive_json()
        assert result["registered"] is False and "Kalibrasi gagal" in result["status"]
        ws.send_json({**message, "corners": corners})
        result = ws.receive_json()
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
        tracker = None
        evidence = None

        def update_grid(self, _frame):
            return np.float32(corners) * (480, 360), "Posisi leher gitar ditemukan"

    guide = GuideSession(automatic=True, detector=False, hand_guard=False)
    guide.detector = object()
    guide.auto = LockedAuto()
    result = guide.process(frame, "C_maj", mode="auto")
    assert result["registered"] is True
    assert result["verification"] == "taper_v2"
    assert result["reason"] == "ready"
    assert result["timing_ms"]["total"] >= 0


def test_overlay_v2_taper_projection_and_touch_toggle(neck_image):
    frame, _ = neck_image
    # Leher trapesium (melebar di fret 4) agar proyeksi fret tinggi (9..13) masih masuk frame 480x360.
    grid = np.float32([[40, 110], [40, 240], [180, 102], [180, 248]])

    class MockOverlayV2:
        tau = 0.14
        last_reason = "ok"
        fingering = ()

        def update(self, _frame):
            return None, grid

    class MockTouchGuard:
        def __init__(self, touching=True):
            self.touching = touching

        def reset(self):
            pass

        def update(self, *_args):
            return self.touching

    guide = GuideSession(automatic=True, detector=False, hand_guard=True, hide_on_touch=False)
    guide.detector = object()
    guide.auto = MockOverlayV2()
    guide.hand_guard = MockTouchGuard(touching=True)

    # Dalam mode latihan gabungan (hide_on_touch=False), titik tetap tampil saat jari menempel.
    res_shown = guide.process(frame, "Fs_sus", mode="auto", hide_on_touch=False)
    assert res_shown["registered"] is True
    assert res_shown["touching"] is True
    assert res_shown["tau"] == 0.14
    assert len(res_shown["points"]) == 5  # F#sus2 = x9 11 11 9 9 (5 senar ditekan)
    assert all(p["fret"] in (9, 11) for p in res_shown["points"])

    # Jika hide_on_touch=True, overlay disembunyikan saat touching=True namun status tetap tercatat.
    res_hidden = guide.process(frame, "Fs_sus", mode="auto", hide_on_touch=True)
    assert res_hidden["registered"] is False
    assert res_hidden["touching"] is True
    assert res_hidden["reason"] == "playing_area_blocked"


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


def test_websocket_practice_combined_guide_and_audio(neck_image):
    frame, corners = neck_image
    out = io.BytesIO()
    frame.save(out, format="JPEG")
    silent_pcm = base64.b64encode((np.zeros(SAMPLE_RATE, dtype=np.int16)).tobytes()).decode()

    with client.websocket_connect("/ws/practice") as ws:
        ws.send_json({"type": "target", "target": "Bs_maj"})
        assert ws.receive_json()["type"] == "error"

        ws.send_json({"type": "target", "target": "A_sus2", "mode": "manual", "hide_on_touch": False})
        ws.send_json({
            "type": "frame",
            "chord": "A_sus2",
            "mode": "manual",
            "hide_on_touch": False,
            "corners": corners,
            "image": base64.b64encode(out.getvalue()).decode(),
        })
        guide_msg = ws.receive_json()
        assert guide_msg["type"] == "guide"
        assert guide_msg["registered"] is True
        assert [(p["string"], p["fret"]) for p in guide_msg["points"]] == [(4, 2), (3, 2)]

        ws.send_json({"type": "audio", "sample_rate": SAMPLE_RATE, "audio": silent_pcm})
        level_msg = ws.receive_json()
        assert level_msg["type"] == "level"


def test_filter_false_nuts_rejects_misclassified_interior_fret():
    def line(x, score=0.7):
        pts = np.column_stack([np.full(6, float(x)), np.linspace(120.0, 220.0, 6)])
        return FretLine(pts, score)

    real_nut = line(460, 0.85)
    fake_nut = line(360, 0.45)  # misclassified fret 2
    frets = [line(410, 0.56), line(315, 0.67), line(275, 0.78), line(240, 0.70), line(210, 0.57)]
    kept = _filter_false_nuts([fake_nut, real_nut], frets)
    assert kept == [real_nut]
    assert _filter_false_nuts([fake_nut], frets) == []

