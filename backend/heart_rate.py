"""Heart rate estimator with warm-up, quality gating, rolling median, and freshness tracking."""

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple
import numpy as np

from backend.config import (
    BPM_HISTORY_POINTS,
    BPM_MEDIAN_WINDOW,
    CONSISTENCY_TOLERANCE_BPM,
    ESTIMATION_INTERVAL_SECONDS,
    MAX_BPM_JUMP,
    MAX_BRIGHTNESS,
    MAX_RGB_STEP_JUMP,
    MEASUREMENT_TIMEOUT_SECONDS,
    MIN_BRIGHTNESS,
    MIN_SNR_QUALITY,
    SIGNAL_HISTORY_POINTS,
    WARMUP_SECONDS,
    WINDOW_SECONDS,
)
from backend.face_detection import FaceROIResult
from backend.signal_processing import estimate_bpm_fft


@dataclass
class HeartRateState:
    """Current heart rate estimation state for API/UI consumption."""
    bpm: Optional[float]
    raw_bpm: Optional[float]
    confidence: float
    signal_quality: str  # "good", "fair", "poor", "unknown"
    status_message: str
    face_detected: bool
    roi_tracking: bool
    signal_valid: bool
    warmup_progress: float  # 0.0 to 1.0
    raw_signal: List[float]
    processed_signal: List[float]
    bpm_history: List[float]


class HeartRateEstimator:
    """Maintains sliding window of facial RGB samples and estimates stabilized BPM."""

    def __init__(self):
        self.timestamps: Deque[float] = deque()
        self.rgb_samples: Deque[Tuple[float, float, float]] = deque()
        self.bpm_history: Deque[float] = deque(maxlen=BPM_HISTORY_POINTS)
        self.raw_bpm_window: Deque[float] = deque(maxlen=BPM_MEDIAN_WINDOW)
        self.smoothed_bpm: Optional[float] = None
        self.last_valid_timestamp: Optional[float] = None
        self.last_estimation_timestamp: Optional[float] = None
        self.last_valid_state: Optional[HeartRateState] = None
        self.pending_outlier_bpm: Optional[float] = None
        self.pending_outlier_count: int = 0
        self.last_raw_signal: List[float] = []
        self.last_processed_signal: List[float] = []
        self.last_snr: float = 0.0

    def reset(self) -> None:
        """Clear all buffers and reset BPM state."""
        self.timestamps.clear()
        self.rgb_samples.clear()
        self.bpm_history.clear()
        self.raw_bpm_window.clear()
        self.smoothed_bpm = None
        self.last_valid_timestamp = None
        self.last_estimation_timestamp = None
        self.last_valid_state = None
        self.pending_outlier_bpm = None
        self.pending_outlier_count = 0
        self.last_raw_signal = []
        self.last_processed_signal = []
        self.last_snr = 0.0

    def _invalid_state(
        self,
        status_message: str,
        face_detected: bool,
        roi_tracking: bool,
        signal_quality: str = "poor",
        raw_bpm: Optional[float] = None,
        confidence: float = 0.0,
    ) -> HeartRateState:
        """Return an explicit invalid-measurement state with no stale BPM."""
        return HeartRateState(
            bpm=None,
            raw_bpm=raw_bpm,
            confidence=confidence,
            signal_quality=signal_quality,
            status_message=status_message,
            face_detected=face_detected,
            roi_tracking=roi_tracking,
            signal_valid=False,
            warmup_progress=self._warmup_progress(),
            raw_signal=self.last_raw_signal[-SIGNAL_HISTORY_POINTS:],
            processed_signal=self.last_processed_signal[-SIGNAL_HISTORY_POINTS:],
            bpm_history=list(self.bpm_history),
        )

    def update(self, timestamp: float, roi_result: FaceROIResult) -> HeartRateState:
        """Process a new frame's ROI result and return updated heart rate state."""
        if (
            self.last_valid_timestamp is not None
            and (timestamp - self.last_valid_timestamp) > MEASUREMENT_TIMEOUT_SECONDS
        ):
            self.smoothed_bpm = None

        if not roi_result.detected or roi_result.rgb_means is None:
            return self._invalid_state(
                status_message="Face not detected. Position your face properly.",
                face_detected=False,
                roi_tracking=False,
            )

        if roi_result.brightness < MIN_BRIGHTNESS:
            return self._invalid_state(
                status_message="Insufficient lighting. Please move to a brighter area.",
                face_detected=True,
                roi_tracking=True,
            )

        if roi_result.brightness > MAX_BRIGHTNESS:
            return self._invalid_state(
                status_message="Overexposed lighting. Reduce direct light on your face.",
                face_detected=True,
                roi_tracking=True,
            )

        if roi_result.excessive_motion:
            return self._invalid_state(
                status_message="Keep your face still for accurate measurement.",
                face_detected=True,
                roi_tracking=True,
            )

        # Reject sudden frame-to-frame RGB jumps (blinks, auto-exposure shifts)
        if self.rgb_samples:
            prev_rgb = np.array(self.rgb_samples[-1], dtype=np.float64)
            curr_rgb = np.array(roi_result.rgb_means, dtype=np.float64)
            if np.max(np.abs(curr_rgb - prev_rgb)) > MAX_RGB_STEP_JUMP:
                return self._invalid_state(
                    status_message="Sudden lighting or expression change. Hold still.",
                    face_detected=True,
                    roi_tracking=True,
                )

        # Append valid sample and trim window
        self.timestamps.append(timestamp)
        self.rgb_samples.append(roi_result.rgb_means)
        while self.timestamps and (timestamp - self.timestamps[0]) > WINDOW_SECONDS:
            self.timestamps.popleft()
            self.rgb_samples.popleft()

        progress = self._warmup_progress()
        if progress < 1.0:
            return self._invalid_state(
                status_message="Measuring heart rate... Keep your face still.",
                face_detected=True,
                roi_tracking=True,
                signal_quality="unknown",
            )

        # Rate-limit FFT estimation to reduce frame-to-frame jitter
        if (
            self.last_estimation_timestamp is not None
            and (timestamp - self.last_estimation_timestamp) < ESTIMATION_INTERVAL_SECONDS
            and self.last_valid_state is not None
        ):
            return self.last_valid_state

        self.last_estimation_timestamp = timestamp
        analysis = estimate_bpm_fft(list(self.timestamps), list(self.rgb_samples))
        if not analysis.valid:
            return self._invalid_state(
                status_message="Low signal quality. Hold still and face the camera.",
                face_detected=True,
                roi_tracking=True,
            )

        self.last_raw_signal = analysis.raw_signal[-SIGNAL_HISTORY_POINTS:]
        self.last_processed_signal = analysis.processed_signal[-SIGNAL_HISTORY_POINTS:]
        self.last_snr = analysis.snr

        if analysis.snr < MIN_SNR_QUALITY:
            return self._invalid_state(
                status_message="Low signal quality. Keep your face still.",
                face_detected=True,
                roi_tracking=True,
                raw_bpm=round(analysis.bpm, 1),
                confidence=round(analysis.snr, 2),
            )

        # Consecutive-window consistency & outlier rejection
        candidate_bpm = analysis.bpm
        if self.smoothed_bpm is not None and abs(candidate_bpm - self.smoothed_bpm) > MAX_BPM_JUMP:
            if (
                self.pending_outlier_bpm is not None
                and abs(candidate_bpm - self.pending_outlier_bpm) <= CONSISTENCY_TOLERANCE_BPM
            ):
                self.pending_outlier_count += 1
            else:
                self.pending_outlier_bpm = candidate_bpm
                self.pending_outlier_count = 1

            # Require 3 consecutive consistent windows before accepting a large jump
            if self.pending_outlier_count < 3:
                candidate_bpm = float(np.median(self.raw_bpm_window)) if self.raw_bpm_window else self.smoothed_bpm
            else:
                self.pending_outlier_bpm = None
                self.pending_outlier_count = 0
        else:
            self.pending_outlier_bpm = None
            self.pending_outlier_count = 0

        # Rolling median filter
        self.raw_bpm_window.append(candidate_bpm)
        median_bpm = float(np.median(self.raw_bpm_window))

        # Confidence-based exponential smoothing
        confidence = min(1.0, analysis.snr * 1.8)
        alpha = 0.10 + 0.15 * confidence
        if self.smoothed_bpm is None:
            self.smoothed_bpm = median_bpm
        else:
            self.smoothed_bpm = alpha * median_bpm + (1.0 - alpha) * self.smoothed_bpm

        self.last_valid_timestamp = timestamp
        rounded_bpm = round(float(self.smoothed_bpm), 1)
        self.bpm_history.append(rounded_bpm)

        quality = "good" if analysis.snr >= 0.38 else "fair"
        state = HeartRateState(
            bpm=rounded_bpm,
            raw_bpm=round(analysis.bpm, 1),
            confidence=round(confidence, 2),
            signal_quality=quality,
            status_message="Measurement successful.",
            face_detected=True,
            roi_tracking=True,
            signal_valid=True,
            warmup_progress=1.0,
            raw_signal=self.last_raw_signal,
            processed_signal=self.last_processed_signal,
            bpm_history=list(self.bpm_history),
        )
        self.last_valid_state = state
        return state

    def _warmup_progress(self) -> float:
        if len(self.timestamps) < 2:
            return 0.0
        elapsed = self.timestamps[-1] - self.timestamps[0]
        return float(min(1.0, max(0.0, elapsed / WARMUP_SECONDS)))
