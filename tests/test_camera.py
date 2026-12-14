"""Tests for CameraManager lifecycle, stop reset, and mocked physical disconnect."""

import time
from unittest.mock import patch
import numpy as np

from backend.camera import CameraManager


class _MockCaptureDisconnect:
    """Mock VideoCapture that yields 2 frames then simulates physical disconnect."""

    def __init__(self, *args, **kwargs):
        self._opened = True
        self._calls = 0

    def isOpened(self):
        return self._opened

    def set(self, prop, val):
        return True

    def read(self):
        self._calls += 1
        if self._calls <= 2:
            frame = np.full((240, 320, 3), 120, dtype=np.uint8)
            return True, frame
        return False, None

    def release(self):
        self._opened = False


class _MockCaptureFailOpen:
    def __init__(self, *args, **kwargs):
        pass

    def isOpened(self):
        return False

    def release(self):
        pass


def test_camera_stop_resets_bpm_to_zero():
    cm = CameraManager()
    # Simulate an active measurement state
    cm._estimator.bpm_history.append(74.0)
    res = cm.stop()
    assert res["ok"] is True
    status = cm.get_status()
    assert status["running"] is False
    assert status["camera_status"] == "stopped"
    assert status["bpm"] == 0.0
    assert status["bpm_history"] == []
    assert status["signal_valid"] is False


def test_camera_disconnect_resets_state():
    cm = CameraManager()
    with patch("backend.camera.cv2.VideoCapture", _MockCaptureDisconnect):
        cm.start(camera_index=0)
        # Wait for mock capture to read 2 frames and disconnect
        for _ in range(30):
            st = cm.get_status()
            if st["camera_status"] == "error":
                break
            time.sleep(0.05)

    st = cm.get_status()
    assert st["running"] is False
    assert st["camera_status"] == "error"
    assert st["bpm"] == 0.0
    assert st["signal_valid"] is False
    assert "disconnected" in st["status_message"].lower()


def test_camera_init_failure_sets_error_and_zero_bpm():
    cm = CameraManager()
    with patch("backend.camera.cv2.VideoCapture", _MockCaptureFailOpen):
        cm.start(camera_index=9)
        for _ in range(20):
            st = cm.get_status()
            if st["camera_status"] == "error":
                break
            time.sleep(0.05)

    st = cm.get_status()
    assert st["running"] is False
    assert st["camera_status"] == "error"
    assert st["bpm"] == 0.0
    assert st["signal_valid"] is False
