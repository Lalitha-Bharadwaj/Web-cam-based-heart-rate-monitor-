"""Heart rate estimator with warm-up, quality gating, and temporal smoothing."""

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple
import numpy as np

from backend.config import (
    BPM_HISTORY_POINTS,
    MAX_BPM_JUMP,
    MAX_BRIGHTNESS,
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
    warmup_progress: float  # 0.0 to 1.0
    raw_signal: List[float]
    processed_signal: List[float]
    bpm_history: List[float]


class HeartRateEstimator:
    """Maintains sliding window of facial RGB samples and estimates smoothed BPM."""

    def __init__(self):
        self.timestamps: Deque[float] = deque()
        self.rgb_samples: Deque[Tuple[float, float, float]] = deque()
        self.bpm_history: Deque[float] = deque(maxlen=BPM_HISTORY_POINTS)
        self.smoothed_bpm: Optional[float] = None
        self.last_raw_signal: List[float] = []
        self.last_processed_signal: List[float] = []
        self.last_snr: float = 0.0

    def reset(self) -> None:
        """Clear all buffers and reset BPM state."""
        self.timestamps.clear()
        self.rgb_samples.clear()
        self.bpm_history.clear()
        self.smoothed_bpm = None
        self.last_raw_signal = []
        self.last_processed_signal = []
        self.last_snr = 0.0

    def update(self, timestamp: float, roi_result: FaceROIResult) -> HeartRateState:
        """Process a new frame's ROI result and return updated heart rate state."""
        if not roi_result.detected or roi_result.rgb_means is None:
            return HeartRateState(
                bpm=self.smoothed_bpm,
                raw_bpm=None,
                confidence=0.0,
                signal_quality="poor",
                status_message="Face not detected. Position your face properly.",
                face_detected=False,
                roi_tracking=False,
                warmup_progress=self._warmup_progress(),
                raw_signal=self.last_raw_signal[-SIGNAL_HISTORY_POINTS:],
                processed_signal=self.last_processed_signal[-SIGNAL_HISTORY_POINTS:],
                bpm_history=list(self.bpm_history),
            )

        if roi_result.brightness < MIN_BRIGHTNESS:
            return HeartRateState(
                bpm=self.smoothed_bpm,
                raw_bpm=None,
                confidence=0.0,
                signal_quality="poor",
                status_message="Insufficient lighting. Please move to a brighter area.",
                face_detected=True,
                roi_tracking=True,
                warmup_progress=self._warmup_progress(),
                raw_signal=self.last_raw_signal[-SIGNAL_HISTORY_POINTS:],
                processed_signal=self.last_processed_signal[-SIGNAL_HISTORY_POINTS:],
                bpm_history=list(self.bpm_history),
            )

        if roi_result.brightness > MAX_BRIGHTNESS:
            return HeartRateState(
                bpm=self.smoothed_bpm,
                raw_bpm=None,
                confidence=0.0,
                signal_quality="poor",
                status_message="Overexposed lighting. Reduce direct light on your face.",
                face_detected=True,
                roi_tracking=True,
                warmup_progress=self._warmup_progress(),
                raw_signal=self.last_raw_signal[-SIGNAL_HISTORY_POINTS:],
                processed_signal=self.last_processed_signal[-SIGNAL_HISTORY_POINTS:],
                bpm_history=list(self.bpm_history),
            )

        if roi_result.excessive_motion:
            return HeartRateState(
                bpm=self.smoothed_bpm,
                raw_bpm=None,
                confidence=0.0,
                signal_quality="poor",
                status_message="Keep your face still for accurate measurement.",
                face_detected=True,
                roi_tracking=True,
                warmup_progress=self._warmup_progress(),
                raw_signal=self.last_raw_signal[-SIGNAL_HISTORY_POINTS:],
                processed_signal=self.last_processed_signal[-SIGNAL_HISTORY_POINTS:],
                bpm_history=list(self.bpm_history),
            )

        # Append valid sample and trim window
        self.timestamps.append(timestamp)
        self.rgb_samples.append(roi_result.rgb_means)
        while self.timestamps and (timestamp - self.timestamps[0]) > WINDOW_SECONDS:
            self.timestamps.popleft()
            self.rgb_samples.popleft()

        progress = self._warmup_progress()
        if progress < 1.0:
            return HeartRateState(
                bpm=None,
                raw_bpm=None,
                confidence=0.0,
                signal_quality="unknown",
                status_message="Measuring heart rate... Keep your face still.",
                face_detected=True,
                roi_tracking=True,
                warmup_progress=progress,
                raw_signal=self.last_raw_signal[-SIGNAL_HISTORY_POINTS:],
                processed_signal=self.last_processed_signal[-SIGNAL_HISTORY_POINTS:],
                bpm_history=list(self.bpm_history),
            )

        analysis = estimate_bpm_fft(list(self.timestamps), list(self.rgb_samples))
        if not analysis.valid:
            return HeartRateState(
                bpm=self.smoothed_bpm,
                raw_bpm=None,
                confidence=0.0,
                signal_quality="poor",
                status_message="Low signal quality. Hold still and face the camera.",
                face_detected=True,
                roi_tracking=True,
                warmup_progress=1.0,
                raw_signal=self.last_raw_signal[-SIGNAL_HISTORY_POINTS:],
                processed_signal=self.last_processed_signal[-SIGNAL_HISTORY_POINTS:],
                bpm_history=list(self.bpm_history),
            )

        self.last_raw_signal = analysis.raw_signal[-SIGNAL_HISTORY_POINTS:]
        self.last_processed_signal = analysis.processed_signal[-SIGNAL_HISTORY_POINTS:]
        self.last_snr = analysis.snr

        if analysis.snr < MIN_SNR_QUALITY:
            return HeartRateState(
                bpm=self.smoothed_bpm,
                raw_bpm=round(analysis.bpm, 1),
                confidence=round(analysis.snr, 2),
                signal_quality="poor",
                status_message="Low signal quality. Keep your face still.",
                face_detected=True,
                roi_tracking=True,
                warmup_progress=1.0,
                raw_signal=self.last_raw_signal,
                processed_signal=self.last_processed_signal,
                bpm_history=list(self.bpm_history),
            )

        # Reject sudden unrealistic BPM jumps
        candidate_bpm = analysis.bpm
        if self.smoothed_bpm is not None and abs(candidate_bpm - self.smoothed_bpm) > MAX_BPM_JUMP:
            # Dampen large jump instead of accepting it raw
            candidate_bpm = self.smoothed_bpm + np.sign(candidate_bpm - self.smoothed_bpm) * (
                MAX_BPM_JUMP * 0.35
            )

        if self.smoothed_bpm is None:
            self.smoothed_bpm = candidate_bpm
        else:
            self.smoothed_bpm = 0.25 * candidate_bpm + 0.75 * self.smoothed_bpm

        rounded_bpm = round(float(self.smoothed_bpm), 1)
        self.bpm_history.append(rounded_bpm)

        quality = "good" if analysis.snr >= 0.38 else "fair"
        return HeartRateState(
            bpm=rounded_bpm,
            raw_bpm=round(analysis.bpm, 1),
            confidence=round(min(1.0, analysis.snr * 1.8), 2),
            signal_quality=quality,
            status_message="Measurement successful.",
            face_detected=True,
            roi_tracking=True,
            warmup_progress=1.0,
            raw_signal=self.last_raw_signal,
            processed_signal=self.last_processed_signal,
            bpm_history=list(self.bpm_history),
        )

    def _warmup_progress(self) -> float:
        if len(self.timestamps) < 2:
            return 0.0
        elapsed = self.timestamps[-1] - self.timestamps[0]
        return float(min(1.0, max(0.0, elapsed / WARMUP_SECONDS)))
