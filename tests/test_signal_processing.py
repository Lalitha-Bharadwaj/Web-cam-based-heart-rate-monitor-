"""Synthetic signal tests for rPPG signal processing."""

import numpy as np
from backend.signal_processing import estimate_bpm_fft


def _make_synthetic_rgb(bpm: float, duration: float = 10.0, fs: float = 30.0, noise: float = 0.05):
    rng = np.random.default_rng(42)
    n = int(duration * fs)
    # Slightly uneven timestamps to test resampling
    timestamps = np.linspace(0.0, duration, n) + rng.normal(0.0, 0.002, n)
    timestamps = np.sort(timestamps)

    freq = bpm / 60.0
    pulse = np.sin(2.0 * np.pi * freq * timestamps)

    # Skin-like RGB means with subtle pulsatile modulation (strongest in Green)
    r = 140.0 + 0.3 * pulse + rng.normal(0.0, noise, n)
    g = 115.0 + 1.2 * pulse + rng.normal(0.0, noise, n)
    b = 95.0 + 0.4 * pulse + rng.normal(0.0, noise, n)
    rgb = list(zip(r.tolist(), g.tolist(), b.tolist()))
    return timestamps.tolist(), rgb


def test_estimate_bpm_72():
    ts, rgb = _make_synthetic_rgb(bpm=72.0)
    res = estimate_bpm_fft(ts, rgb)
    assert res.valid is True
    assert abs(res.bpm - 72.0) < 2.5
    assert res.snr > 0.3


def test_estimate_bpm_105():
    ts, rgb = _make_synthetic_rgb(bpm=105.0)
    res = estimate_bpm_fft(ts, rgb)
    assert res.valid is True
    assert abs(res.bpm - 105.0) < 3.0
    assert res.snr > 0.3


def test_flat_signal_rejected():
    ts = np.linspace(0.0, 10.0, 200).tolist()
    rgb = [(120.0, 100.0, 80.0)] * 200
    res = estimate_bpm_fft(ts, rgb)
    assert res.valid is False
