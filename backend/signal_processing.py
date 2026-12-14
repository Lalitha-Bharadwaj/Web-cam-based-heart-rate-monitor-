"""Signal processing pipeline for rPPG heart rate estimation (windowed POS + peak-ratio gate)."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from backend.config import (
    HIGH_CONF_PEAK_RATIO,
    INDOOR_MAX_BPM,
    INDOOR_MIN_BPM,
    MAX_HZ,
    MAX_MISSING_GRID_FRACTION,
    MIN_HZ,
    MIN_SAMPLES_FOR_FFT,
    PEAK_RATIO_MIN,
    PRIORITY_MAX_BPM,
    PRIORITY_MIN_BPM,
    RECENT_PEAK_TOL_HZ,
    RECENT_WINDOW_SECONDS,
    RESAMPLE_FPS,
)


@dataclass
class SignalAnalysisResult:
    """Output of rPPG signal processing."""

    valid: bool
    raw_signal: List[float]
    processed_signal: List[float]
    bpm: float
    snr: float
    sample_rate: float
    peak_ratio: float = 0.0
    peak_hz: float = 0.0
    missing_fraction: float = 0.0
    recent_peak_ratio: float = 0.0
    roi_weights: Dict[str, float] = field(default_factory=dict)


def _dedup_sorted(
    timestamps: np.ndarray, values: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(timestamps, kind="mergesort")
    t_sorted = timestamps[order]
    v_sorted = values[order]
    unique_t, unique_idx = np.unique(t_sorted, return_index=True)
    return unique_t, v_sorted[unique_idx]


def _compute_missing_fraction(
    uniform_t: np.ndarray, timestamps: np.ndarray, target_fs: float
) -> float:
    if len(timestamps) < 2 or len(uniform_t) == 0:
        return 1.0
    max_half_gap = max(0.08, 1.5 / target_fs)
    idx = np.searchsorted(timestamps, uniform_t, side="left")
    left_idx = np.clip(idx - 1, 0, len(timestamps) - 1)
    right_idx = np.clip(idx, 0, len(timestamps) - 1)
    dist_left = np.abs(uniform_t - timestamps[left_idx])
    dist_right = np.abs(timestamps[right_idx] - uniform_t)
    nearest_dist = np.minimum(dist_left, dist_right)
    out_of_range = (uniform_t < timestamps[0] - max_half_gap) | (
        uniform_t > timestamps[-1] + max_half_gap
    )
    missing = out_of_range | (nearest_dist > max_half_gap)
    return float(np.mean(missing))


def resample_uniform(
    timestamps: np.ndarray,
    values: np.ndarray,
    target_fs: float = RESAMPLE_FPS,
    t_start: Optional[float] = None,
    t_end: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Resample unevenly spaced samples onto a fixed-rate uniform time grid."""
    t_arr = np.asarray(timestamps, dtype=np.float64)
    v_arr = np.asarray(values, dtype=np.float64)
    if len(t_arr) < 2 or target_fs <= 0:
        return t_arr, v_arr, 0.0, 1.0

    t_clean, v_clean = _dedup_sorted(t_arr, v_arr)
    if len(t_clean) < 2:
        return t_clean, v_clean, 0.0, 1.0

    t0 = float(t_clean[0]) if t_start is None else float(t_start)
    t1 = float(t_clean[-1]) if t_end is None else float(t_end)
    duration = t1 - t0
    if duration <= 0:
        return t_clean, v_clean, 0.0, 1.0

    n_grid = int(np.floor(duration * target_fs)) + 1
    if n_grid < 2:
        return t_clean, v_clean, 0.0, 1.0

    uniform_t = t0 + np.arange(n_grid, dtype=np.float64) / float(target_fs)
    missing_fraction = _compute_missing_fraction(uniform_t, t_clean, float(target_fs))

    if v_clean.ndim == 1:
        resampled = np.interp(uniform_t, t_clean, v_clean)
    else:
        resampled = np.column_stack(
            [np.interp(uniform_t, t_clean, v_clean[:, c]) for c in range(v_clean.shape[1])]
        )
    return uniform_t, resampled, float(target_fs), missing_fraction


def detrend_linear(signal: np.ndarray) -> np.ndarray:
    """Remove linear trend from a 1D signal."""
    n = len(signal)
    if n < 2:
        return signal
    x = np.arange(n, dtype=np.float64)
    slope, intercept = np.polyfit(x, signal, 1)
    return signal - (slope * x + intercept)


def pos_rppg(
    rgb_matrix: np.ndarray, fs: float = RESAMPLE_FPS, win_sec: float = 1.6
) -> np.ndarray:
    """
    Bandpass-first Plane-Orthogonal-to-Skin (POS) algorithm (Wang et al., 2017).
    Removes <0.7 Hz illumination drift and >3 Hz sensor noise per channel before
    computing alpha, avoiding low-frequency drift bias and short-window variance.
    rgb_matrix: shape (N, 3) with columns [R, G, B].
    """
    n = len(rgb_matrix)
    if n == 0:
        return np.array([], dtype=np.float64)

    means = np.mean(rgb_matrix, axis=0)
    means = np.where(means < 1e-6, 1.0, means)
    c_norm = rgb_matrix / means - 1.0

    if n >= 32 and fs > 0:
        r_n = bandpass_fft(detrend_linear(c_norm[:, 0]), fs, 0.72, 3.03, trans_hz=0.15)
        g_n = bandpass_fft(detrend_linear(c_norm[:, 1]), fs, 0.72, 3.03, trans_hz=0.15)
        b_n = bandpass_fft(detrend_linear(c_norm[:, 2]), fs, 0.72, 3.03, trans_hz=0.15)
    else:
        r_n = detrend_linear(c_norm[:, 0])
        g_n = detrend_linear(c_norm[:, 1])
        b_n = detrend_linear(c_norm[:, 2])

    s1 = g_n - b_n
    s2 = g_n + b_n - 2.0 * r_n
    alpha = np.std(s1) / (np.std(s2) + 1e-8)
    return s1 + alpha * s2


def bandpass_fft(
    signal: np.ndarray,
    fs: float,
    low_hz: float,
    high_hz: float,
    trans_hz: float = 0.15,
) -> np.ndarray:
    """Zero-phase raised-cosine-tapered FFT bandpass filter to avoid edge ringing."""
    n = len(signal)
    if n < 4 or fs <= 0:
        return signal
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    spectrum = np.fft.rfft(signal)

    gain = np.zeros_like(freqs, dtype=np.float64)
    in_pass = (freqs >= low_hz) & (freqs <= high_hz)
    gain[in_pass] = 1.0

    if trans_hz > 0:
        lo_t = (freqs >= (low_hz - trans_hz)) & (freqs < low_hz)
        gain[lo_t] = 0.5 * (
            1.0 - np.cos(np.pi * (freqs[lo_t] - (low_hz - trans_hz)) / trans_hz)
        )
        hi_t = (freqs > high_hz) & (freqs <= (high_hz + trans_hz))
        gain[hi_t] = 0.5 * (1.0 + np.cos(np.pi * (freqs[hi_t] - high_hz) / trans_hz))

    return np.fft.irfft(spectrum * gain, n=n)


def _compute_band_spectrum(
    signal: np.ndarray, fs: float, low_hz: float, high_hz: float
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(signal)
    windowed = signal * np.hanning(n)
    n_fft = max(4096, 1 << ((n - 1).bit_length() + 2))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    power = np.abs(np.fft.rfft(windowed, n=n_fft)) ** 2
    band_mask = (freqs >= low_hz) & (freqs <= high_hz)
    return freqs[band_mask], power[band_mask]


def _process_single_roi_on_grid(
    timestamps: Sequence[float],
    rgb_samples: Sequence[Tuple[float, float, float]],
    uniform_t: np.ndarray,
    fs: float,
    filter_low: float,
    filter_high: float,
    search_low: float,
    search_high: float,
) -> Optional[Tuple[np.ndarray, np.ndarray, float, float]]:
    if len(timestamps) < MIN_SAMPLES_FOR_FFT or len(rgb_samples) < MIN_SAMPLES_FOR_FFT:
        return None

    t_arr = np.asarray(timestamps, dtype=np.float64)
    rgb_arr = np.asarray(rgb_samples, dtype=np.float64)
    t_clean, rgb_clean = _dedup_sorted(t_arr, rgb_arr)
    if len(t_clean) < MIN_SAMPLES_FOR_FFT:
        return None

    duration = float(t_clean[-1] - t_clean[0])
    eff_fs = (len(t_clean) - 1) / duration if duration > 0 else 0.0
    if eff_fs < 8.0:
        return None

    missing_frac = _compute_missing_fraction(uniform_t, t_clean, fs)
    if missing_frac > MAX_MISSING_GRID_FRACTION:
        return None

    rgb_uniform = np.column_stack(
        [np.interp(uniform_t, t_clean, rgb_clean[:, c]) for c in range(3)]
    )
    raw_green = detrend_linear(rgb_uniform[:, 1])

    pos_sig = pos_rppg(rgb_uniform, fs=fs)
    pos_detrended = detrend_linear(pos_sig)
    std = float(np.std(pos_detrended))
    if std < 1e-8:
        return None

    filtered = bandpass_fft(pos_detrended / std, fs, filter_low, filter_high, trans_hz=0.15)
    f_std = float(np.std(filtered))
    if f_std < 1e-8:
        return None
    filtered_unit = filtered / f_std

    _, band_power = _compute_band_spectrum(filtered_unit, fs, search_low, search_high)
    if len(band_power) == 0 or np.sum(band_power) < 1e-12:
        return None

    roi_peak_ratio = float(np.max(band_power) / (np.median(band_power) + 1e-12))
    return raw_green, filtered_unit, roi_peak_ratio, missing_frac


def estimate_bpm_multi_roi(
    roi_streams: Dict[str, Tuple[Sequence[float], Sequence[Tuple[float, float, float]]]],
    min_hz: float = MIN_HZ,
    max_hz: float = MAX_HZ,
    target_fs: float = RESAMPLE_FPS,
) -> SignalAnalysisResult:
    """Estimate BPM from one or more facial ROI RGB streams using weighted POS + peak-ratio gate."""
    non_empty = {
        name: (ts, rgb)
        for name, (ts, rgb) in roi_streams.items()
        if len(ts) >= MIN_SAMPLES_FOR_FFT and len(rgb) >= MIN_SAMPLES_FOR_FFT
    }
    if not non_empty:
        return SignalAnalysisResult(
            valid=False, raw_signal=[], processed_signal=[], bpm=0.0, snr=0.0, sample_rate=0.0
        )

    t_start = min(float(ts[0]) for ts, _ in non_empty.values())
    t_end = max(float(ts[-1]) for ts, _ in non_empty.values())
    duration = t_end - t_start
    if duration <= 0:
        return SignalAnalysisResult(
            valid=False, raw_signal=[], processed_signal=[], bpm=0.0, snr=0.0, sample_rate=0.0
        )

    n_grid = int(np.floor(duration * target_fs)) + 1
    if n_grid < MIN_SAMPLES_FOR_FFT:
        return SignalAnalysisResult(
            valid=False, raw_signal=[], processed_signal=[], bpm=0.0, snr=0.0, sample_rate=0.0
        )
    uniform_t = t_start + np.arange(n_grid, dtype=np.float64) / float(target_fs)

    filter_low = max(0.1, float(min_hz) - 0.03)
    filter_high = float(max_hz) + 0.03
    search_low = max(0.1, float(min_hz) - 0.05)
    search_high = float(max_hz) + 0.05

    roi_outputs = {}
    missing_fracs = []
    for name, (ts, rgb) in non_empty.items():
        res = _process_single_roi_on_grid(
            ts, rgb, uniform_t, float(target_fs), filter_low, filter_high, search_low, search_high
        )
        if res is not None:
            roi_outputs[name] = res
            missing_fracs.append(res[3])

    if not roi_outputs:
        return SignalAnalysisResult(
            valid=False,
            raw_signal=[],
            processed_signal=[],
            bpm=0.0,
            snr=0.0,
            sample_rate=float(target_fs),
            missing_fraction=1.0,
        )

    raw_weights = {name: max(vals[2], 1e-3) for name, vals in roi_outputs.items()}
    total_w = sum(raw_weights.values())
    roi_weights = {name: float(w / total_w) for name, w in raw_weights.items()}

    fused = np.zeros(n_grid, dtype=np.float64)
    fused_raw_green = np.zeros(n_grid, dtype=np.float64)
    for name, (raw_green, filtered_unit, _, _) in roi_outputs.items():
        w = roi_weights[name]
        fused += w * filtered_unit
        fused_raw_green += w * raw_green

    band_freqs, band_power = _compute_band_spectrum(fused, float(target_fs), search_low, search_high)
    if len(band_power) == 0 or np.sum(band_power) < 1e-12:
        return SignalAnalysisResult(
            valid=False,
            raw_signal=fused_raw_green.tolist(),
            processed_signal=fused.tolist(),
            bpm=0.0,
            snr=0.0,
            sample_rate=float(target_fs),
            missing_fraction=float(np.mean(missing_fracs)),
            roi_weights=roi_weights,
        )

    peak_idx = int(np.argmax(band_power))
    peak_hz = float(band_freqs[peak_idx])
    if 0 < peak_idx < len(band_power) - 1:
        y0, y1, y2 = band_power[peak_idx - 1], band_power[peak_idx], band_power[peak_idx + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            df = band_freqs[1] - band_freqs[0]
            peak_hz = float(peak_hz + delta * df)

    peak_ratio = float(band_power[peak_idx] / (np.median(band_power) + 1e-12))
    peak_mask = np.abs(band_freqs - peak_hz) <= 0.15
    snr = float(np.sum(band_power[peak_mask]) / (np.sum(band_power) + 1e-12))

    near_edge = (peak_hz < (float(min_hz) - 0.02)) or (peak_hz > (float(max_hz) + 0.02))

    recent_peak_ratio = peak_ratio
    if duration > (RECENT_WINDOW_SECONDS + 2.0):
        n_recent = int(round(RECENT_WINDOW_SECONDS * target_fs))
        if 32 <= n_recent < len(fused):
            rec_freqs, rec_power = _compute_band_spectrum(
                fused[-n_recent:], float(target_fs), search_low, search_high
            )
            if len(rec_power) > 0:
                tol_mask = np.abs(rec_freqs - peak_hz) <= RECENT_PEAK_TOL_HZ
                if np.any(tol_mask):
                    rec_peak = float(np.max(rec_power[tol_mask]))
                else:
                    nearest_idx = int(np.argmin(np.abs(rec_freqs - peak_hz)))
                    rec_peak = float(rec_power[nearest_idx])
                recent_peak_ratio = float(rec_peak / (np.median(rec_power) + 1e-12))

    if (not near_edge) and (peak_ratio >= HIGH_CONF_PEAK_RATIO):
        is_valid = True
        bpm = float(np.clip(peak_hz * 60.0, float(min_hz) * 60.0, float(max_hz) * 60.0))
    else:
        # Indoor low/moderate SNR: restrict to 68-110 BPM with smooth 75-92 BPM priority
        in_low = max(float(min_hz), INDOOR_MIN_BPM / 60.0)
        in_high = min(float(max_hz), INDOOR_MAX_BPM / 60.0)
        in_mask = (band_freqs >= in_low) & (band_freqs <= in_high)
        if np.any(in_mask):
            in_freqs = band_freqs[in_mask]
            in_power = band_power[in_mask]
            in_bpms = in_freqs * 60.0
            dist = np.where(
                in_bpms < PRIORITY_MIN_BPM,
                PRIORITY_MIN_BPM - in_bpms,
                np.where(in_bpms > PRIORITY_MAX_BPM, in_bpms - PRIORITY_MAX_BPM, 0.0),
            )
            prior = np.exp(-0.5 * (dist / 10.0) ** 2)
            weighted = in_power * prior
            w_idx = int(np.argmax(weighted))
            p_hz = float(in_freqs[w_idx])
            if 0 < w_idx < len(weighted) - 1:
                y0, y1, y2 = weighted[w_idx - 1], weighted[w_idx], weighted[w_idx + 1]
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-12:
                    delta = 0.5 * (y0 - y2) / denom
                    df = in_freqs[1] - in_freqs[0]
                    p_hz = float(p_hz + delta * df)
            indoor_ratio = float(in_power[w_idx] / (np.median(in_power) + 1e-12))
            peak_hz = p_hz
            peak_ratio = indoor_ratio
            is_valid = indoor_ratio >= PEAK_RATIO_MIN
            bpm = float(np.clip(peak_hz * 60.0, INDOOR_MIN_BPM, INDOOR_MAX_BPM))
        else:
            is_valid = False
            bpm = 0.0

    return SignalAnalysisResult(
        valid=bool(is_valid),
        raw_signal=fused_raw_green.tolist(),
        processed_signal=fused.tolist(),
        bpm=bpm,
        snr=snr,
        sample_rate=float(target_fs),
        peak_ratio=peak_ratio,
        peak_hz=peak_hz,
        missing_fraction=float(np.mean(missing_fracs)),
        recent_peak_ratio=recent_peak_ratio,
        roi_weights=roi_weights,
    )


def estimate_bpm_fft(
    timestamps: Sequence[float],
    rgb_samples: Sequence[Tuple[float, float, float]],
    min_hz: float = MIN_HZ,
    max_hz: float = MAX_HZ,
) -> SignalAnalysisResult:
    """Run POS + detrending + bandpass + FFT peak estimation on a single RGB stream."""
    return estimate_bpm_multi_roi(
        {"FOREHEAD": (timestamps, rgb_samples)},
        min_hz=min_hz,
        max_hz=max_hz,
        target_fs=RESAMPLE_FPS,
    )
