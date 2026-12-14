"""API endpoint tests using FastAPI TestClient."""

from unittest.mock import patch
from fastapi.testclient import TestClient

from backend.app import app

client = TestClient(app)


class _MockOpenCap:
    def __init__(self, *args, **kwargs):
        self._opened = True
        self._i = 0

    def isOpened(self):
        return self._opened

    def set(self, prop, val):
        return True

    def read(self):
        import numpy as np
        self._i += 1
        return True, np.full((240, 320, 3), 120 + (self._i % 20), dtype=np.uint8)

    def release(self):
        self._opened = False


def test_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_frontend_index():
    res = client.get("/")
    assert res.status_code == 200
    assert "Webcam Heart Rate Monitor" in res.text
    assert "toggleBtn" in res.text


def test_status_and_reset():
    res = client.get("/api/status")
    assert res.status_code == 200
    data = res.json()
    for key in (
        "running",
        "camera_status",
        "display_state",
        "display_text",
        "bpm",
        "next_update_in",
        "face_lock_seconds",
        "frame_age_ms",
        "held_ticks",
    ):
        assert key in data
    assert data["display_state"] == "camera_off"
    assert data["bpm"] is None

    reset_res = client.post("/api/reset")
    assert reset_res.status_code == 200
    assert reset_res.json()["ok"] is True


def test_toggle_twice_returns_to_original_state():
    initial = client.get("/api/status").json()
    assert initial["running"] is False
    assert initial["display_state"] == "camera_off"

    with patch("backend.camera.cv2.VideoCapture", _MockOpenCap):
        r1 = client.post("/api/toggle?camera_index=0")
        assert r1.status_code == 200
        assert r1.json()["ok"] is True
        assert r1.json()["running"] is True

        r2 = client.post("/api/toggle?camera_index=0")
        assert r2.status_code == 200
        assert r2.json()["ok"] is True
        assert r2.json()["running"] is False

    after = client.get("/api/status").json()
    assert after["running"] is False
    assert after["display_state"] == "camera_off"
    assert after["bpm"] is None
