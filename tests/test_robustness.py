"""Robustness & regression tests for 3 s warm-up, 0 s delay cadence, and indoor resting range."""

import numpy as np
import pytest

from backend.face_detection import FaceROIResult
from backend.heart_rate import HeartRateEstimator


def _synth_rgb(t: float, rng: np.random.Generator, pulse_bpm=None, base=(140.0, 115.0, 95.0)):
    drift = 2.0 * np.sin(2.0 * np.pi * 0.07 * t) + 1.5 * np.sin(2.0 * np.pi * 0.23 * t)
    wobble = 1.2 * np.sin(2.0 * np.pi * (1.0 + 0.3 * np.sin(0.2 * t)) * t)
    common = drift + wobble
    r = base[0] + 1.0 * common + rng.normal(0.0, 0.9)
    g = base[1] + 0.8 * common + rng.normal(0.0, 0.9)
    b = base[2] + 0.6 * common + rng.normal(0.0, 0.9)
    if pulse_bpm is not None:
        p = np.sin(2.0 * np.pi * (pulse_bpm / 60.0) * t)
        r += 0.3 * p
        g += 1.0 * p
        b += 0.4 * p
    return (float(r), float(g), float(b))


def _roi(rgb):
    return FaceROIResult(
        detected=True,
        face_box=(100, 100, 200, 200),
        roi_boxes=[(160, 106, 80, 24), (124, 200, 44, 36), (232, 200, 44, 36)],
        rgb_means=rgb,
        brightness=120.0,
        motion_px=0.2,
        excessive_motion=False,
        roi_names=["FOREHEAD", "L CHEEK", "R CHEEK"],
        per_roi_rgb={"FOREHEAD": rgb, "L CHEEK": rgb, "R CHEEK": rgb},
    )


def _no_face():
    return FaceROIResult(
        detected=False,
        face_box=None,
        roi_boxes=[],
        rgb_means=None,
        brightness=120.0,
        motion_px=0.0,
        excessive_motion=False,
    )


def test_indoor_low_snr_stays_within_resting_band_and_populates_history():
    rng = np.random.default_rng(101)
    est = HeartRateEstimator()
    bpms = []
    for i in range(25 * 30):
        t = i / 30.0
        st = est.update(t, _roi(_synth_rgb(t, rng, pulse_bpm=None)))
        if st.display_state == "live":
            assert 68 <= st.bpm <= 110
            assert st.next_update_in == 0.0
            bpms.append(st.bpm)
    assert len(bpms) > 0
    assert len(est.bpm_history) > 0
    # Gradual smooth changes (<= 2 BPM per step)
    diffs = [abs(b - a) for a, b in zip(bpms, bpms[1:])]
    assert max(diffs) <= 2


def test_gradual_slew_limit_on_bpm_step_change():
    rng = np.random.default_rng(602)
    est = HeartRateEstimator()
    bpms = []
    for i in range(30 * 30):
        t = i / 30.0
        pulse = 72.0 if t < 15.0 else 108.0
        st = est.update(t, _roi(_synth_rgb(t, rng, pulse_bpm=pulse)))
        if st.display_state == "live":
            bpms.append(st.bpm)
    assert len(bpms) > 10
    diffs = [abs(b - a) for a, b in zip(bpms, bpms[1:])]
    assert max(diffs) <= 2, f"Sudden BPM jump detected: max_diff={max(diffs)}"


def test_pulse_72bpm_accuracy_and_steady_state_stability():
    errors = []
    first_live_times = []
    max_tick_diffs = []

    for seed in range(5):
        rng = np.random.default_rng(200 + seed)
        est = HeartRateEstimator()
        first_t = None
        tick_bpms = []
        for i in range(40 * 30):
            t = i / 30.0
            st = est.update(t, _roi(_synth_rgb(t, rng, pulse_bpm=72.0)))
            if st.display_state == "live":
                if first_t is None:
                    first_t = t
                if t >= 12.0:
                    errors.append(abs(st.bpm - 72.0))
                if i % 15 == 0:
                    tick_bpms.append(st.bpm)
        assert first_t is not None and first_t <= 5.0
        first_live_times.append(first_t)
        if len(tick_bpms) >= 2:
            diffs = [abs(b - a) for a, b in zip(tick_bpms, tick_bpms[1:])]
            max_tick_diffs.append(max(diffs))

    p95_err = float(np.percentile(errors, 95))
    assert p95_err <= 3.0, f"p95 error {p95_err:.2f} BPM > 3.0"
    assert all(d <= 2 for d in max_tick_diffs), f"Steady-state jump > 2 BPM: {max_tick_diffs}"


def test_exposure_step_plus10_recovers_within_10s():
    rng = np.random.default_rng(301)
    est = HeartRateEstimator()
    recovered_t = None
    for i in range(40 * 30):
        t = i / 30.0
        base = (150.0, 125.0, 105.0) if t >= 20.0 else (140.0, 115.0, 95.0)
        st = est.update(t, _roi(_synth_rgb(t, rng, pulse_bpm=72.0, base=base)))
        if t >= 23.0 and st.display_state == "live" and abs(st.bpm - 72) <= 3:
            recovered_t = t - 20.0
            break
    assert recovered_t is not None and recovered_t <= 10.0, f"Recovered in {recovered_t}s"


def test_face_loss_clears_immediately_and_restarts_3s_timer():
    rng = np.random.default_rng(501)
    est = HeartRateEstimator()

    last_live = None
    for i in range(15 * 30):
        t = i / 30.0
        last_live = est.update(t, _roi(_synth_rgb(t, rng, pulse_bpm=72.0)))
    assert last_live.display_state == "live" and last_live.bpm is not None

    for i in range(15 * 30, 18 * 30):
        t = i / 30.0
        st = est.update(t, _no_face())
        assert st.display_state == "no_face"
        assert st.bpm is None
        assert st.bpm_history == []
        assert st.raw_signal == []
        assert st.warmup_progress == 0.0

    for i in range(18 * 30, 21 * 30 - 1):
        t = i / 30.0
        st = est.update(t, _roi(_synth_rgb(t, rng, pulse_bpm=72.0)))
        assert st.bpm is None


@pytest.mark.parametrize("target_bpm", [45, 90, 120, 150])
def test_wide_bpm_range_accuracy(target_bpm):
    rng = np.random.default_rng(700 + target_bpm)
    est = HeartRateEstimator()
    st = None
    for i in range(35 * 30 + 1):
        t = i / 30.0
        st = est.update(t, _roi(_synth_rgb(t, rng, pulse_bpm=float(target_bpm))))
    assert st is not None
    assert st.display_state == "live"
    assert abs(st.bpm - target_bpm) <= 3, f"Target {target_bpm}, got {st.bpm}"
