"""Unit tests for HeartRateEstimator 5 s warm-up, quality gating, and latch behavior."""

import numpy as np
from backend.face_detection import FaceROIResult
from backend.heart_rate import HeartRateEstimator


def _make_roi(rgb, brightness=120.0, motion_px=0.5, excessive_motion=False):
    return FaceROIResult(
        detected=True,
        face_box=(100, 100, 200, 200),
        roi_boxes=[(160, 106, 80, 24), (124, 200, 44, 36), (232, 200, 44, 36)],
        rgb_means=rgb,
        brightness=brightness,
        motion_px=motion_px,
        excessive_motion=excessive_motion,
        roi_names=["FOREHEAD", "L CHEEK", "R CHEEK"],
        per_roi_rgb={"FOREHEAD": rgb, "L CHEEK": rgb, "R CHEEK": rgb},
    )


def test_warmup_and_convergence():
    est = HeartRateEstimator()
    fs = 30.0
    freq = 75.0 / 60.0

    pre_5s_bpms = []
    last_state = None
    for i in range(450):  # 15 s
        t = i / fs
        pulse = np.sin(2.0 * np.pi * freq * t)
        rgb = (140.0 + 0.3 * pulse, 115.0 + 1.2 * pulse, 95.0 + 0.4 * pulse)
        last_state = est.update(t, _make_roi(rgb))
        if t < 3.0 and last_state.bpm is not None:
            pre_5s_bpms.append(last_state.bpm)

    assert pre_5s_bpms == []
    assert last_state is not None
    assert last_state.warmup_progress == 1.0
    assert last_state.display_state == "live"
    assert last_state.bpm is not None
    assert abs(last_state.bpm - 75) <= 3
    assert last_state.signal_quality in ("good", "fair")


def test_insufficient_lighting_rejected():
    est = HeartRateEstimator()
    state = est.update(1.0, _make_roi((20.0, 20.0, 20.0), brightness=15.0))
    assert state.display_state == "poor_signal"
    assert state.bpm is None
    assert state.signal_quality == "poor"
    assert "dim" in state.status_message.lower()


def test_excessive_motion_rejected():
    est = HeartRateEstimator()
    state = est.update(1.0, _make_roi((140.0, 115.0, 95.0), motion_px=35.0, excessive_motion=True))
    assert state.display_state == "poor_signal"
    assert state.bpm is None
    assert state.signal_quality == "poor"
    assert "motion" in state.status_message.lower() or "still" in state.status_message.lower()
