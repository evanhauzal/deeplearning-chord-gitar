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
    guide = GuideSession()
    assert not guide.process(frame, "C_maj")["registered"]
    result = guide.process(frame, "C_maj", corners)
    assert result["registered"] and len(result["points"]) == 3
    assert [(p["string"], p["fret"], p["finger"]) for p in result["points"]] == [(5, 3, 3), (4, 2, 2), (2, 1, 1)]
    assert all(0 < p["x"] < 1 and 0 < p["y"] < 1 for p in result["points"])
    shifted = Image.fromarray(np.roll(np.asarray(frame), 3, axis=1))
    moved = guide.process(shifted, "C_maj")
    assert moved["registered"]
    assert abs((moved["points"][0]["x"] - result["points"][0]["x"]) * 480 - 3) < 1
    assert guide.process(shifted, "A_min")["registered"]  # chord boleh berubah tanpa kalibrasi ulang
    with pytest.raises(ValueError):
        guide.process(frame, "C_maj", [[0, 0]] * 4)
    assert not guide.process(frame, "C_maj")["registered"]  # kalibrasi invalid membuang overlay lama


def test_websocket_guide_requires_calibration_and_rejects_invalid(neck_image):
    frame, corners = neck_image
    out = io.BytesIO()
    frame.save(out, format="JPEG")
    with TestClient(app).websocket_connect("/ws/fret-guide") as ws:
        message = {"type": "frame", "chord": "C_maj", "image": base64.b64encode(out.getvalue()).decode()}
        ws.send_json(message)
        assert ws.receive_json()["registered"] is False
        ws.send_json({**message, "corners": [[0, 0]] * 4})
        result = ws.receive_json()
        assert result["registered"] is False and "Kalibrasi gagal" in result["status"]
        ws.send_json({**message, "corners": corners})
        result = ws.receive_json()
        assert result["registered"] is True and len(result["points"]) == 3
        ws.send_json({**message, "chord": "A_min"})
        assert ws.receive_json()["registered"] is True
