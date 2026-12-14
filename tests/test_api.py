"""API endpoint tests using FastAPI TestClient."""

from fastapi.testclient import TestClient
from backend.app import app

client = TestClient(app)


def test_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_frontend_index():
    res = client.get("/")
    assert res.status_code == 200
    assert "Webcam Heart Rate Monitor" in res.text


def test_status_and_reset():
    res = client.get("/api/status")
    assert res.status_code == 200
    data = res.json()
    assert "camera_status" in data
    assert "bpm" in data

    reset_res = client.post("/api/reset")
    assert reset_res.status_code == 200
    assert reset_res.json()["ok"] is True
