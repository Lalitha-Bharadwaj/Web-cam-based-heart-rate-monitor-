"""Synthetic signal tests for rPPG signal processing."""

import numpy as np
from backend.signal_processing import estimate_bpm_fft, resample_uniform


def _make_synthetic_rgb(bpm: float, duration: float = 15.0, fs: float = 30.0, noise: float = 0.05):
    rng = np.random.default_rng(42)
    n = int(duration * fs)
    timestamps = np.linspace(0.0, duration, n) + rng.normal(0.0, 0.002, n)
    timestamps = np.sort(timestamps)

    freq = bpm / 60.0
    pulse = np.sin(2.0 * np.pi * freq * timestamps)

    r = 140.0 + 0.3 * pulse + rng.normal(0.0, noise, n)
    g = 115.0 + 1.2 * pulse + rng.normal(0.0, noise, n)
    b = 95.0 + 0.4 * pulse + rng.normal(0.0, noise, n)
    rgb = list(zip(r.tolist(), g.tolist(), b.tolist()))
    return timestamps.tolist(), rgb


def test_estimate_bpm_72():
    ts, rgb = _make_synthetic_rgb(bpm=72.0)
    res = estimate_bpm_fft(ts, rgb)
    assert res.valid is True
    assert abs(res.bpm - 72.0) <= 2.0
    assert res.peak_ratio >= 15.0


def test_estimate_bpm_105():
    ts, rgb = _make_synthetic_rgb(bpm=105.0)
    res = estimate_bpm_fft(ts, rgb)
    assert res.valid is True
    assert abs(res.bpm - 105.0) <= 2.5
    assert res.peak_ratio >= 15.0


def test_flat_signal_rejected():
    ts = np.linspace(0.0, 10.0, 200).tolist()
    rgb = [(120.0, 100.0, 80.0)] * 200
    res = estimate_bpm_fft(ts, rgb)
    assert res.valid is False


def test_resample_uniform_detects_missing_gap():
    ts1 = np.linspace(0.0, 4.0, 121)
    ts2 = np.linspace(8.0, 12.0, 121)
    ts = np.concatenate([ts1, ts2])
    vals = np.sin(ts)
    _, _, fs, missing_frac = resample_uniform(ts, vals, target_fs=30.0)
    assert fs == 30.0
    assert missing_frac > 0.25


def test_sliding_window_pos_rejects_strong_chromatic_drift():
    rng = np.random.default_rng(99)
    n = 450  # 15 s at 30 Hz
    t = np.arange(n, dtype=np.float64) / 30.0
    drift = 6.0 * np.sin(2.0 * np.pi * 0.35 * t)
    pulse = np.sin(2.0 * np.pi * (74.0 / 60.0) * t)
    r = 140.0 + 1.0 * drift + 0.3 * pulse + rng.normal(0.0, 0.8, n)
    g = 115.0 + 0.8 * drift + 2.5 * np.sin(2.0 * np.pi * 0.30 * t) + 1.0 * pulse + rng.normal(0.0, 0.8, n)
    b = 95.0 + 0.6 * drift + 0.4 * pulse + rng.normal(0.0, 0.8, n)
    rgb = list(zip(r.tolist(), g.tolist(), b.tolist()))
    res = estimate_bpm_fft(t.tolist(), rgb)
    assert res.valid is True
    assert abs(res.bpm - 74.0) <= 2.5
    assert res.peak_ratio >= 15.0
