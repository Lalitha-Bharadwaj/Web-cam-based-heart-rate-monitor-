"""Unit tests for HeartRateEstimator quality gating and warm-up."""

import numpy as np
from backend.face_detection import FaceROIResult
from backend.heart_rate import HeartRateEstimator


def test_warmup_and_convergence():
    est = HeartRateEstimator()
    fs = 30.0
    freq = 75.0 / 60.0

    last_state = None
    for i in range(300):
        t = i / fs
        pulse = np.sin(2.0 * np.pi * freq * t)
        roi = FaceROIResult(
            detected=True,
            face_box=(100, 100, 200, 200),
            roi_boxes=[(140, 120, 80, 30)],
            rgb_means=(140.0 + 0.3 * pulse, 115.0 + 1.2 * pulse, 95.0 + 0.4 * pulse),
            brightness=120.0,
            motion_px=0.5,
            excessive_motion=False,
        )
        last_state = est.update(t, roi)

    assert last_state is not None
    assert last_state.warmup_progress == 1.0
    assert last_state.bpm is not None
    assert abs(last_state.bpm - 75.0) < 4.0
    assert last_state.signal_quality in ("good", "fair")


def test_insufficient_lighting_rejected():
    est = HeartRateEstimator()
    roi = FaceROIResult(
        detected=True,
        face_box=(100, 100, 200, 200),
        roi_boxes=[(140, 120, 80, 30)],
        rgb_means=(20.0, 20.0, 20.0),
        brightness=15.0,
        motion_px=0.0,
        excessive_motion=False,
    )
    state = est.update(1.0, roi)
    assert state.signal_quality == "poor"
    assert "lighting" in state.status_message.lower()


def test_excessive_motion_rejected():
    est = HeartRateEstimator()
    roi = FaceROIResult(
        detected=True,
        face_box=(100, 100, 200, 200),
        roi_boxes=[(140, 120, 80, 30)],
        rgb_means=(140.0, 115.0, 95.0),
        brightness=120.0,
        motion_px=35.0,
        excessive_motion=True,
    )
    state = est.update(1.0, roi)
    assert state.signal_quality == "poor"
    assert "still" in state.status_message.lower()
