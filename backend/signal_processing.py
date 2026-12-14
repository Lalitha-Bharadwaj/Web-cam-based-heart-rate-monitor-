"""Signal processing pipeline for rPPG heart rate estimation (POS + FFT)."""

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

from backend.config import MIN_HZ, MAX_HZ, MIN_SAMPLES_FOR_FFT


@dataclass
class SignalAnalysisResult:
    """Output of rPPG signal processing."""
    valid: bool
    raw_signal: List[float]
    processed_signal: List[float]
    bpm: float
    snr: float
    sample_rate: float


def resample_uniform(
    timestamps: np.ndarray, values: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Resample unevenly spaced samples onto a uniform time grid."""
    t_start = timestamps[0]
    t_end = timestamps[-1]
    duration = t_end - t_start
    if duration <= 0 or len(timestamps) < 2:
        return timestamps, values, 0.0

    n_samples = len(timestamps)
    fs = (n_samples - 1) / duration
    uniform_t = np.linspace(t_start, t_end, n_samples)

    if values.ndim == 1:
        resampled = np.interp(uniform_t, timestamps, values)
    else:
        resampled = np.column_stack(
            [np.interp(uniform_t, timestamps, values[:, c]) for c in range(values.shape[1])]
        )
    return uniform_t, resampled, float(fs)


def detrend_linear(signal: np.ndarray) -> np.ndarray:
    """Remove linear trend from a 1D signal."""
    n = len(signal)
    if n < 2:
        return signal
    x = np.arange(n, dtype=np.float64)
    slope, intercept = np.polyfit(x, signal, 1)
    return signal - (slope * x + intercept)


def pos_rppg(rgb_matrix: np.ndarray) -> np.ndarray:
    """
    Plane-Orthogonal-to-Skin (POS) algorithm (Wang et al., 2017).
    rgb_matrix: shape (N, 3) with columns [R, G, B].
    """
    means = np.mean(rgb_matrix, axis=0)
    means = np.where(means < 1e-6, 1.0, means)
    c_norm = rgb_matrix / means - 1.0

    r_n = c_norm[:, 0]
    g_n = c_norm[:, 1]
    b_n = c_norm[:, 2]

    s1 = g_n - b_n
    s2 = g_n + b_n - 2.0 * r_n

    std1 = np.std(s1)
    std2 = np.std(s2)
    alpha = std1 / (std2 + 1e-8)
    h = s1 + alpha * s2
    return h


def bandpass_fft(signal: np.ndarray, fs: float, low_hz: float, high_hz: float) -> np.ndarray:
    """Zero-phase FFT bandpass filter."""
    n = len(signal)
    if n < 4 or fs <= 0:
        return signal
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    spectrum = np.fft.rfft(signal)
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    spectrum[~mask] = 0.0
    return np.fft.irfft(spectrum, n=n)


def estimate_bpm_fft(
    timestamps: List[float],
    rgb_samples: List[Tuple[float, float, float]],
    min_hz: float = MIN_HZ,
    max_hz: float = MAX_HZ,
) -> SignalAnalysisResult:
    """Run POS + detrending + bandpass + FFT peak estimation on buffered RGB samples."""
    if len(timestamps) < MIN_SAMPLES_FOR_FFT or len(rgb_samples) < MIN_SAMPLES_FOR_FFT:
        return SignalAnalysisResult(
            valid=False,
            raw_signal=[],
            processed_signal=[],
            bpm=0.0,
            snr=0.0,
            sample_rate=0.0,
        )

    t_arr = np.asarray(timestamps, dtype=np.float64)
    rgb_arr = np.asarray(rgb_samples, dtype=np.float64)

    _, rgb_uniform, fs = resample_uniform(t_arr, rgb_arr)
    if fs < 8.0:
        return SignalAnalysisResult(
            valid=False,
            raw_signal=[],
            processed_signal=[],
            bpm=0.0,
            snr=0.0,
            sample_rate=fs,
        )

    # Raw green-channel detrended for visualization
    raw_green = detrend_linear(rgb_uniform[:, 1])

    # POS signal
    pos_sig = pos_rppg(rgb_uniform)
    pos_detrended = detrend_linear(pos_sig)

    # Normalize
    std = np.std(pos_detrended)
    if std < 1e-8:
        return SignalAnalysisResult(
            valid=False,
            raw_signal=raw_green.tolist(),
            processed_signal=pos_detrended.tolist(),
            bpm=0.0,
            snr=0.0,
            sample_rate=fs,
        )
    pos_norm = pos_detrended / std

    # Bandpass filter
    filtered = bandpass_fft(pos_norm, fs, min_hz, max_hz)

    # Hann window + zero-padded FFT for finer frequency resolution
    n = len(filtered)
    windowed = filtered * np.hanning(n)
    n_fft = max(1024, 1 << (n - 1).bit_length() + 2)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    power = np.abs(np.fft.rfft(windowed, n=n_fft)) ** 2

    band_mask = (freqs >= min_hz) & (freqs <= max_hz)
    band_freqs = freqs[band_mask]
    band_power = power[band_mask]

    if len(band_power) == 0 or np.sum(band_power) < 1e-12:
        return SignalAnalysisResult(
            valid=False,
            raw_signal=raw_green.tolist(),
            processed_signal=filtered.tolist(),
            bpm=0.0,
            snr=0.0,
            sample_rate=fs,
        )

    peak_idx = int(np.argmax(band_power))
    peak_hz = float(band_freqs[peak_idx])

    # Parabolic interpolation around peak
    if 0 < peak_idx < len(band_power) - 1:
        y0, y1, y2 = band_power[peak_idx - 1], band_power[peak_idx], band_power[peak_idx + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            df = band_freqs[1] - band_freqs[0]
            peak_hz = float(peak_hz + delta * df)

    # SNR: power within +-0.15 Hz of peak vs total band power
    peak_mask = np.abs(band_freqs - peak_hz) <= 0.15
    signal_power = float(np.sum(band_power[peak_mask]))
    total_power = float(np.sum(band_power))
    snr = signal_power / (total_power + 1e-12)

    bpm = peak_hz * 60.0

    return SignalAnalysisResult(
        valid=True,
        raw_signal=raw_green.tolist(),
        processed_signal=filtered.tolist(),
        bpm=float(bpm),
        snr=float(snr),
        sample_rate=fs,
    )
