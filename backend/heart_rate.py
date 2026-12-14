"""Heart rate estimator with session buffers, spike clipping, and 5 s latch/hold/drop logic."""

from collections import deque
from dataclasses import dataclass
import logging
import math
from typing import Deque, Dict, List, Optional, Tuple
import numpy as np

from backend.config import (
    ARTIFACT_RESET_FRACTION,
    ARTIFACT_RESET_MIN_SAMPLES,
    ARTIFACT_RESET_WINDOW_SECONDS,
    BPM_HISTORY_POINTS,
    DEBUG_LOGGING,
    ESTIMATE_INTERVAL_SECONDS,
    FIRST_ESTIMATE_SECONDS,
    HIGH_CONF_PEAK_RATIO,
    MAX_BPM_STEP_PER_TICK,
    MAX_BRIGHTNESS,
    MAX_GAP_SECONDS,
    MAX_HELD_TICKS,
    MAX_WINDOW_SECONDS,
    MIN_BRIGHTNESS,
    PEAK_RATIO_MIN,
    SIGNAL_HISTORY_POINTS,
    SPIKE_MAD_MULTIPLIER,
    SPIKE_MEDIAN_WINDOW,
    SPIKE_MIN_BOUND,
)
from backend.face_detection import FaceROIResult
from backend.signal_processing import detrend_linear, estimate_bpm_multi_roi

logger = logging.getLogger(__name__)


@dataclass
class HeartRateState:
    """Current heart rate estimation state for API/UI consumption."""

    bpm: Optional[int]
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
    bpm_history: List[int]
    display_state: str = "no_face"
    display_text: str = "NO FACE DETECTED"
    next_update_in: Optional[float] = None
    face_lock_seconds: float = 0.0
    held_ticks: int = 0
    peak_ratio: float = 0.0


class HeartRateEstimator:
    """Maintains per-ROI session buffers and updates latched BPM every 5.0 seconds."""

    def __init__(self):
        self._roi_ts: Dict[str, Deque[float]] = {}
        self._roi_rgb: Dict[str, Deque[Tuple[float, float, float]]] = {}
        self._roi_ref: Dict[str, Deque[Tuple[float, float, float]]] = {}
        self._artifact_events: Deque[Tuple[float, bool]] = deque()
        self.bpm_history: Deque[int] = deque(maxlen=BPM_HISTORY_POINTS)

        self._session_start_ts: Optional[float] = None
        self._last_sample_ts: Optional[float] = None
        self._last_tick_ts: Optional[float] = None

        self._latched_bpm: Optional[int] = None
        self._smoothed_bpm: Optional[float] = None
        self._accepted_bpms: Deque[float] = deque(maxlen=7)
        self._held_ticks: int = 0

        self._last_tick_state: str = "measuring"
        self._last_tick_message: str = f"Measuring... {int(FIRST_ESTIMATE_SECONDS)} s"
        self._last_confidence: float = 0.0
        self._last_quality: str = "unknown"
        self.last_raw_signal: List[float] = []
        self.last_processed_signal: List[float] = []
        self.last_peak_ratio: float = 0.0
        self.last_raw_bpm: Optional[float] = None

    def reset(self) -> None:
        """Clear all session buffers, timers, latched BPM, and chart history."""
        self._roi_ts.clear()
        self._roi_rgb.clear()
        self._roi_ref.clear()
        self._artifact_events.clear()
        self.bpm_history.clear()

        self._session_start_ts = None
        self._last_sample_ts = None
        self._last_tick_ts = None

        self._latched_bpm = None
        self._smoothed_bpm = None
        self._accepted_bpms.clear()
        self._held_ticks = 0

        self._last_tick_state = "measuring"
        self._last_tick_message = f"Measuring... {int(FIRST_ESTIMATE_SECONDS)} s"
        self._last_confidence = 0.0
        self._last_quality = "unknown"
        self.last_raw_signal = []
        self.last_processed_signal = []
        self.last_peak_ratio = 0.0
        self.last_raw_bpm = None

    def _record_artifact(self, timestamp: float, is_artifact: bool) -> float:
        self._artifact_events.append((timestamp, is_artifact))
        while (
            self._artifact_events
            and (timestamp - self._artifact_events[0][0]) > ARTIFACT_RESET_WINDOW_SECONDS
        ):
            self._artifact_events.popleft()
        if len(self._artifact_events) < ARTIFACT_RESET_MIN_SAMPLES:
            return 0.0
        return sum(1 for _, bad in self._artifact_events if bad) / len(self._artifact_events)

    def _append_sample(
        self, timestamp: float, name: str, rgb: Tuple[float, float, float], clip: bool
    ) -> bool:
        ts_q = self._roi_ts.setdefault(name, deque())
        rgb_q = self._roi_rgb.setdefault(name, deque())
        ref_q = self._roi_ref.setdefault(name, deque(maxlen=SPIKE_MEDIAN_WINDOW))

        was_clipped = False
        stored_rgb = rgb

        if clip and len(ref_q) >= 3:
            ref_arr = np.asarray(ref_q, dtype=np.float64)
            curr = np.asarray(rgb, dtype=np.float64)
            med = np.median(ref_arr, axis=0)
            mad = np.median(np.abs(ref_arr - med), axis=0)
            bound = np.maximum(SPIKE_MAD_MULTIPLIER * mad, SPIKE_MIN_BOUND)
            if np.any(np.abs(curr - med) > bound):
                was_clipped = True
                stored_rgb = tuple(np.clip(curr, med - bound, med + bound).tolist())

        if not was_clipped:
            ref_q.append(rgb)

        ts_q.append(timestamp)
        rgb_q.append(stored_rgb)
        while ts_q and (timestamp - ts_q[0]) > MAX_WINDOW_SECONDS:
            ts_q.popleft()
            rgb_q.popleft()

        return was_clipped

    def _build_state(
        self,
        display_state: str,
        status_message: str,
        face_detected: bool,
        roi_tracking: bool,
        signal_quality: str,
        warmup_progress: float,
        face_lock_seconds: float,
        next_update_in: Optional[float],
        confidence: float = 0.0,
    ) -> HeartRateState:
        display_map = {
            "no_face": "NO FACE DETECTED",
            "measuring": "Measuring...",
            "poor_signal": "Poor signal",
            "live": str(self._latched_bpm) if self._latched_bpm is not None else "Measuring...",
        }
        is_live = display_state == "live" and self._latched_bpm is not None
        bpm_val = int(self._latched_bpm) if is_live else None

        raw_sig = self.last_raw_signal[-SIGNAL_HISTORY_POINTS:] if face_detected else []
        if face_detected and not raw_sig:
            raw_sig = self._live_raw_green()

        return HeartRateState(
            bpm=bpm_val,
            raw_bpm=self.last_raw_bpm,
            confidence=round(confidence, 2),
            signal_quality=signal_quality,
            status_message=status_message,
            face_detected=face_detected,
            roi_tracking=roi_tracking,
            signal_valid=is_live,
            warmup_progress=round(float(min(1.0, max(0.0, warmup_progress))), 2),
            raw_signal=raw_sig,
            processed_signal=(
                self.last_processed_signal[-SIGNAL_HISTORY_POINTS:] if face_detected else []
            ),
            bpm_history=list(self.bpm_history) if face_detected else [],
            display_state=display_state,
            display_text=display_map.get(display_state, status_message),
            next_update_in=round(max(0.0, next_update_in), 1)
            if next_update_in is not None
            else None,
            face_lock_seconds=round(max(0.0, face_lock_seconds), 2),
            held_ticks=self._held_ticks,
            peak_ratio=round(self.last_peak_ratio, 2),
        )

    def _live_raw_green(self) -> List[float]:
        """Return detrended green channel during initial warm-up so rPPG chart streams live."""
        if not self._roi_rgb:
            return []
        longest = max(self._roi_rgb.values(), key=len)
        if len(longest) < 2:
            return []
        greens = np.array([rgb[1] for rgb in longest], dtype=np.float64)[
            -SIGNAL_HISTORY_POINTS:
        ]
        return detrend_linear(greens).tolist()

    def _evaluate_tick(self, face_lock_seconds: float) -> None:
        roi_streams = {
            name: (list(self._roi_ts[name]), list(self._roi_rgb[name]))
            for name in self._roi_ts
        }
        analysis = estimate_bpm_multi_roi(roi_streams)
        if analysis.raw_signal:
            self.last_raw_signal = analysis.raw_signal[-SIGNAL_HISTORY_POINTS:]
        if analysis.processed_signal:
            self.last_processed_signal = analysis.processed_signal[-SIGNAL_HISTORY_POINTS:]
        self.last_peak_ratio = analysis.peak_ratio
        self.last_raw_bpm = round(analysis.bpm, 1) if analysis.bpm > 0 else None

        if DEBUG_LOGGING:
            logger.warning(
                "HR tick t=%.1fs valid=%s bpm=%.1f ratio=%.2f recent=%.2f weights=%s",
                face_lock_seconds,
                analysis.valid,
                analysis.bpm,
                analysis.peak_ratio,
                analysis.recent_peak_ratio,
                analysis.roi_weights,
            )

        passed = analysis.valid and analysis.peak_ratio >= PEAK_RATIO_MIN
        if passed:
            new_bpm = float(analysis.bpm)
            high_conf = analysis.peak_ratio >= HIGH_CONF_PEAK_RATIO
            self._held_ticks = 0
            self._accepted_bpms.append(new_bpm)
            med = float(np.median(self._accepted_bpms))

            if self._smoothed_bpm is None:
                self._smoothed_bpm = med
            else:
                alpha = 0.50 if high_conf else 0.20
                target = alpha * med + (1.0 - alpha) * self._smoothed_bpm
                step = float(
                    np.clip(
                        target - self._smoothed_bpm,
                        -MAX_BPM_STEP_PER_TICK,
                        MAX_BPM_STEP_PER_TICK,
                    )
                )
                self._smoothed_bpm = self._smoothed_bpm + step

            self._latched_bpm = int(round(self._smoothed_bpm))
            self.bpm_history.append(self._latched_bpm)
            self._last_tick_state = "live"
            if high_conf:
                self._last_quality = "good" if analysis.peak_ratio >= 25.0 else "fair"
                self._last_confidence = min(1.0, analysis.peak_ratio / 35.0)
            else:
                self._last_quality = "fair"
                self._last_confidence = round(min(0.65, max(0.35, analysis.peak_ratio / 18.0)), 2)
            return

        # Tick failed quality gate
        if self._latched_bpm is not None:
            self._held_ticks += 1
            if self._held_ticks >= MAX_HELD_TICKS:
                self._latched_bpm = None
                self._smoothed_bpm = None
                self._accepted_bpms.clear()
                self._held_ticks = 0
                self._last_tick_state = "poor_signal"
                self._last_quality = "poor"
                self._last_confidence = 0.0
                self._last_tick_message = "Poor signal - noisy signal. Hold still and face the camera."
            else:
                self._last_tick_state = "live"
                self._last_quality = "fair"
        else:
            self._last_quality = "poor"
            self._last_confidence = 0.0
            if face_lock_seconds < MAX_WINDOW_SECONDS:
                self._last_tick_state = "measuring"
                self._last_tick_message = "Hold still. Collecting pulse data..."
            else:
                self._last_tick_state = "poor_signal"
                self._last_tick_message = "Poor signal - noisy signal. Hold still and improve lighting."

    def update(self, timestamp: float, roi_result: FaceROIResult) -> HeartRateState:
        """Process a new frame's ROI result and return updated heart rate state."""
        active_rois = {
            name: rgb for name, rgb in roi_result.per_roi_rgb.items() if rgb is not None
        }
        if not active_rois and roi_result.rgb_means is not None:
            active_rois = {"FOREHEAD": roi_result.rgb_means}

        if not roi_result.detected or not active_rois:
            self.reset()
            return self._build_state(
                display_state="no_face",
                status_message="No face detected. Face the camera.",
                face_detected=False,
                roi_tracking=False,
                signal_quality="unknown",
                warmup_progress=0.0,
                face_lock_seconds=0.0,
                next_update_in=None,
            )

        if (
            self._last_sample_ts is not None
            and (timestamp - self._last_sample_ts) > MAX_GAP_SECONDS
        ):
            self.reset()

        bad_reason: Optional[str] = None
        if roi_result.brightness < MIN_BRIGHTNESS:
            bad_reason = "Poor signal - dim light. Move to a brighter area."
        elif roi_result.brightness > MAX_BRIGHTNESS:
            bad_reason = "Poor signal - glare / overexposed lighting."
        elif roi_result.excessive_motion:
            bad_reason = "Poor signal - excessive motion. Hold still."

        if bad_reason is not None:
            artifact_frac = self._record_artifact(timestamp, True)
            if artifact_frac > ARTIFACT_RESET_FRACTION:
                self.reset()
                return self._build_state(
                    display_state="poor_signal",
                    status_message=bad_reason,
                    face_detected=True,
                    roi_tracking=True,
                    signal_quality="poor",
                    warmup_progress=0.0,
                    face_lock_seconds=0.0,
                    next_update_in=None,
                )

            if self._latched_bpm is None:
                lock_sec = (
                    max(0.0, timestamp - self._session_start_ts)
                    if self._session_start_ts is not None
                    else 0.0
                )
                return self._build_state(
                    display_state="poor_signal",
                    status_message=bad_reason,
                    face_detected=True,
                    roi_tracking=True,
                    signal_quality="poor",
                    warmup_progress=min(1.0, lock_sec / FIRST_ESTIMATE_SECONDS),
                    face_lock_seconds=lock_sec,
                    next_update_in=None,
                )
            # When latched, skip appending this bad frame; tick/hold timer still advances below
            self._last_sample_ts = timestamp
        else:
            any_clipped = False
            for name, rgb in active_rois.items():
                if self._append_sample(timestamp, name, rgb, clip=True):
                    any_clipped = True

            artifact_frac = self._record_artifact(timestamp, any_clipped)
            if artifact_frac > ARTIFACT_RESET_FRACTION:
                # Exposure/lighting step recovery: reset stale baseline and seed immediately
                self.reset()
                for name, rgb in active_rois.items():
                    self._append_sample(timestamp, name, rgb, clip=False)
                self._session_start_ts = timestamp
                self._last_sample_ts = timestamp
                return self._build_state(
                    display_state="measuring",
                    status_message=f"Hold still. Next update in {int(FIRST_ESTIMATE_SECONDS)} s.",
                    face_detected=True,
                    roi_tracking=True,
                    signal_quality="unknown",
                    warmup_progress=0.0,
                    face_lock_seconds=0.0,
                    next_update_in=FIRST_ESTIMATE_SECONDS,
                )

            if self._session_start_ts is None:
                self._session_start_ts = timestamp
            self._last_sample_ts = timestamp

        if self._session_start_ts is None:
            self._session_start_ts = timestamp

        face_lock_seconds = max(0.0, timestamp - self._session_start_ts)
        warmup_progress = min(1.0, face_lock_seconds / FIRST_ESTIMATE_SECONDS)

        if face_lock_seconds < FIRST_ESTIMATE_SECONDS:
            next_in = max(0.0, FIRST_ESTIMATE_SECONDS - face_lock_seconds)
            sec_int = max(1, int(math.ceil(next_in)))
            return self._build_state(
                display_state="measuring",
                status_message=f"Measuring... {sec_int} s",
                face_detected=True,
                roi_tracking=True,
                signal_quality="unknown",
                warmup_progress=warmup_progress,
                face_lock_seconds=face_lock_seconds,
                next_update_in=next_in,
            )

        if (
            self._last_tick_ts is None
            or (timestamp - self._last_tick_ts) >= ESTIMATE_INTERVAL_SECONDS
        ):
            self._last_tick_ts = timestamp
            self._evaluate_tick(face_lock_seconds)

        if self._last_tick_state == "live" and self._latched_bpm is not None:
            return self._build_state(
                display_state="live",
                status_message="Measurement successful.",
                face_detected=True,
                roi_tracking=True,
                signal_quality=self._last_quality,
                warmup_progress=1.0,
                face_lock_seconds=face_lock_seconds,
                next_update_in=0.0,
                confidence=self._last_confidence,
            )

        if self._last_tick_state == "poor_signal":
            return self._build_state(
                display_state="poor_signal",
                status_message=self._last_tick_message,
                face_detected=True,
                roi_tracking=True,
                signal_quality="poor",
                warmup_progress=1.0,
                face_lock_seconds=face_lock_seconds,
                next_update_in=0.0,
            )

        return self._build_state(
            display_state="measuring",
            status_message=self._last_tick_message,
            face_detected=True,
            roi_tracking=True,
            signal_quality="unknown",
            warmup_progress=1.0,
            face_lock_seconds=face_lock_seconds,
            next_update_in=0.0,
        )
