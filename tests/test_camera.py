"""Tests for CameraManager lifecycle, frame health, watchdog, cascade failure, and stop reset."""

import time
from unittest.mock import patch
import numpy as np

from backend.camera import CameraManager
from backend.face_detection import FaceTracker


class _MockCaptureDisconnect:
    """Mock VideoCapture that yields 2 non-black frames then fails 20+ times."""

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
            frame = np.full((240, 320, 3), 120 + self._calls, dtype=np.uint8)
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


class _MockCaptureBlack:
    def __init__(self, *args, **kwargs):
        self._opened = True

    def isOpened(self):
        return self._opened

    def set(self, prop, val):
        return True

    def read(self):
        return True, np.zeros((240, 320, 3), dtype=np.uint8)

    def release(self):
        self._opened = False


class _MockCaptureFrozen:
    def __init__(self, *args, **kwargs):
        self._opened = True
        self._frame = np.full((240, 320, 3), 120, dtype=np.uint8)

    def isOpened(self):
        return self._opened

    def set(self, prop, val):
        return True

    def read(self):
        return True, self._frame.copy()

    def release(self):
        self._opened = False


class _MockCaptureBlockedRead:
    def __init__(self, *args, **kwargs):
        self._opened = True
        self._calls = 0

    def isOpened(self):
        return self._opened

    def set(self, prop, val):
        return True

    def read(self):
        self._calls += 1
        if self._calls == 1:
            return True, np.full((240, 320, 3), 120, dtype=np.uint8)
        time.sleep(2.2)
        return False, None

    def release(self):
        self._opened = False


def test_camera_stop_resets_state_and_buffers():
    cm = CameraManager()
    cm._estimator.bpm_history.append(74)
    cm._estimator._latched_bpm = 74
    res = cm.stop()
    assert res["ok"] is True
    status = cm.get_status()
    assert status["running"] is False
    assert status["camera_status"] == "stopped"
    assert status["display_state"] == "camera_off"
    assert status["bpm"] is None
    assert status["bpm_history"] == []
    assert status["raw_signal"] == []
    assert status["processed_signal"] == []
    assert status["signal_valid"] is False


def test_camera_disconnect_resets_state():
    cm = CameraManager()
    with patch("backend.camera.cv2.VideoCapture", _MockCaptureDisconnect):
        cm.start(camera_index=0)
        for _ in range(60):
            st = cm.get_status()
            if st["display_state"] == "camera_error":
                break
            time.sleep(0.05)

    st = cm.get_status()
    assert st["running"] is False
    assert st["camera_status"] == "error"
    assert st["display_state"] == "camera_error"
    assert st["bpm"] is None
    assert st["signal_valid"] is False
    assert "disconnected" in st["status_message"].lower()


def test_camera_init_failure_sets_error_and_null_bpm():
    cm = CameraManager()
    with patch("backend.camera.cv2.VideoCapture", _MockCaptureFailOpen):
        cm.start(camera_index=9)
        for _ in range(30):
            st = cm.get_status()
            if st["display_state"] == "camera_error":
                break
            time.sleep(0.05)

    st = cm.get_status()
    assert st["running"] is False
    assert st["camera_status"] == "error"
    assert st["display_state"] == "camera_error"
    assert st["bpm"] is None
    assert st["signal_valid"] is False


def test_black_frames_trigger_no_signal():
    cm = CameraManager()
    with patch("backend.camera.cv2.VideoCapture", _MockCaptureBlack):
        cm.start(camera_index=0)
        st = {}
        for _ in range(50):
            st = cm.get_status()
            if st["display_state"] == "no_signal":
                break
            time.sleep(0.05)
    cm.stop()
    assert st["display_state"] == "no_signal"
    assert st["bpm"] is None


def test_frozen_frames_trigger_no_signal():
    cm = CameraManager()
    with patch("backend.camera.cv2.VideoCapture", _MockCaptureFrozen):
        cm.start(camera_index=0)
        st = {}
        for _ in range(50):
            st = cm.get_status()
            if st["display_state"] == "no_signal":
                break
            time.sleep(0.05)
    cm.stop()
    assert st["display_state"] == "no_signal"
    assert st["bpm"] is None


def test_blocked_read_triggers_watchdog_no_signal():
    cm = CameraManager()
    with patch("backend.camera.cv2.VideoCapture", _MockCaptureBlockedRead):
        cm.start(camera_index=0)
        # Wait until active, then past FRAME_STALE_SECONDS (1.5 s)
        time.sleep(1.75)
        st = cm.get_status()
    cm.stop()
    assert st["display_state"] == "no_signal"
    assert st["bpm"] is None


def test_missing_cascade_fails_loudly_no_fallback_box():
    tracker = FaceTracker(cascade_path="nonexistent_cascade_file.xml")
    assert tracker.detector_available is False
    res = tracker.process_frame(np.full((240, 320, 3), 128, dtype=np.uint8))
    assert res.detected is False
    assert res.face_box is None

    cm = CameraManager()
    cm._tracker = tracker
    cm.start(camera_index=0)
    for _ in range(30):
        st = cm.get_status()
        if st["display_state"] == "camera_error":
            break
        time.sleep(0.05)
    assert st["display_state"] == "camera_error"
    assert st["bpm"] is None
    assert "unavailable" in st["status_message"].lower()
