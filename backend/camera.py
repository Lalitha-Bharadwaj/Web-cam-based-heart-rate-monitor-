"""Thread-safe webcam manager, frame health monitoring, watchdog, and processing loop."""

import threading
import time
from typing import Dict, List, Optional
import cv2
import numpy as np

from backend.config import (
    BAD_FRAME_DURATION_SECONDS,
    BLACK_FRAME_MEAN_THRESHOLD,
    DEFAULT_CAMERA_INDEX,
    FRAME_HEIGHT,
    FRAME_STALE_SECONDS,
    FRAME_WIDTH,
    READ_FAIL_TOLERANCE,
    TARGET_FPS,
)
from backend.face_detection import FaceTracker
from backend.heart_rate import HeartRateEstimator, HeartRateState


class CameraManager:
    """Manages webcam capture, face/ROI overlay rendering, and heart rate estimation."""

    def __init__(self):
        self._lock = threading.Lock()
        self._running = False
        self._session_id = 0
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._camera_index: int = DEFAULT_CAMERA_INDEX
        self._camera_status: str = "stopped"  # stopped, initializing, active, error
        self._display_state: str = "camera_off"
        self._error_message: Optional[str] = None
        self._last_frame_monotonic: Optional[float] = None
        self._frame_seq: int = 0

        self._tracker = FaceTracker()
        self._estimator = HeartRateEstimator()
        self._latest_jpeg: Optional[bytes] = None
        self._latest_state: HeartRateState = self._build_inactive_state(
            "Camera is off. Press the toggle to start.",
            display_state="camera_off",
            display_text="CAMERA OFF",
        )

    @staticmethod
    def _build_inactive_state(
        status_message: str,
        display_state: str = "camera_off",
        display_text: str = "CAMERA OFF",
        signal_quality: str = "unknown",
    ) -> HeartRateState:
        """Build a clean non-measuring state with no fabricated BPM."""
        return HeartRateState(
            bpm=None,
            raw_bpm=None,
            confidence=0.0,
            signal_quality=signal_quality,
            status_message=status_message,
            face_detected=False,
            roi_tracking=False,
            signal_valid=False,
            warmup_progress=0.0,
            raw_signal=[],
            processed_signal=[],
            bpm_history=[],
            display_state=display_state,
            display_text=display_text,
            next_update_in=None,
            face_lock_seconds=0.0,
            held_ticks=0,
            peak_ratio=0.0,
        )

    def _reset_to_inactive_state(
        self,
        camera_status: str,
        status_message: str,
        error_message: Optional[str] = None,
        display_state: str = "camera_off",
        display_text: str = "CAMERA OFF",
    ) -> None:
        """Centralized reset for stop, disconnect, and error transitions. Must hold self._lock."""
        self._running = False
        self._camera_status = camera_status
        self._display_state = display_state
        self._error_message = error_message
        self._last_frame_monotonic = None
        self._tracker.reset()
        self._estimator.reset()
        self._latest_jpeg = None
        self._latest_state = self._build_inactive_state(
            status_message=status_message,
            display_state=display_state,
            display_text=display_text,
            signal_quality="poor" if display_state in ("camera_error", "no_signal") else "unknown",
        )

    def start(self, camera_index: Optional[int] = None) -> Dict[str, object]:
        """Start webcam capture and processing thread."""
        with self._lock:
            if camera_index is not None:
                self._camera_index = camera_index
            if self._running:
                return {"ok": True, "running": True, "message": "Monitoring already running."}

            self._session_id += 1
            session_id = self._session_id
            self._reset_to_inactive_state(
                camera_status="initializing",
                status_message="Initializing camera...",
                display_state="starting",
                display_text="Starting...",
            )
            self._running = True
            self._thread = threading.Thread(
                target=self._capture_loop, args=(session_id,), daemon=True
            )
            self._thread.start()
            return {"ok": True, "running": True, "message": "Camera initialization started."}

    def stop(self) -> Dict[str, object]:
        """Stop webcam capture and release resources."""
        with self._lock:
            self._session_id += 1
            self._running = False
            thread = self._thread
            self._thread = None

        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

        with self._lock:
            self._release_camera()
            self._reset_to_inactive_state(
                camera_status="stopped",
                status_message="Camera is off. Press the toggle to start.",
                display_state="camera_off",
                display_text="CAMERA OFF",
            )
        return {"ok": True, "running": False, "message": "Monitoring stopped."}

    def toggle(self, camera_index: Optional[int] = None) -> Dict[str, object]:
        """Toggle webcam monitoring on or off."""
        with self._lock:
            is_running = self._running
        if is_running:
            return self.stop()
        return self.start(camera_index=camera_index)

    def restart(self, camera_index: Optional[int] = None) -> Dict[str, object]:
        """Restart webcam capture."""
        self.stop()
        return self.start(camera_index=camera_index)

    def reset_measurement(self) -> Dict[str, object]:
        """Reset signal buffers without stopping the camera."""
        with self._lock:
            self._tracker.reset()
            self._estimator.reset()
            if self._running:
                self._display_state = "no_face"
                self._latest_state = self._build_inactive_state(
                    status_message="No face detected. Face the camera.",
                    display_state="no_face",
                    display_text="NO FACE DETECTED",
                )
            else:
                self._reset_to_inactive_state(
                    camera_status="stopped",
                    status_message="Camera is off. Press the toggle to start.",
                    display_state="camera_off",
                    display_text="CAMERA OFF",
                )
        return {"ok": True, "message": "Measurement reset."}

    def get_status(self) -> Dict[str, object]:
        """Return current camera and heart-rate state with freshness watchdog."""
        now = time.monotonic()
        with self._lock:
            s = self._latest_state
            frame_age_ms = (
                round(max(0.0, (now - self._last_frame_monotonic) * 1000.0), 1)
                if self._last_frame_monotonic is not None
                else None
            )

            # Frame-freshness watchdog (D12): never serve stale cached BPM if capture stalls
            if (
                self._running
                and self._camera_status == "active"
                and self._last_frame_monotonic is not None
                and (now - self._last_frame_monotonic) > FRAME_STALE_SECONDS
            ):
                return {
                    "running": self._running,
                    "camera_status": self._camera_status,
                    "camera_index": self._camera_index,
                    "error": self._error_message,
                    "display_state": "no_signal",
                    "display_text": "NO SIGNAL",
                    "bpm": None,
                    "raw_bpm": None,
                    "confidence": 0.0,
                    "signal_quality": "poor",
                    "signal_valid": False,
                    "status_message": "No video signal from camera.",
                    "face_detected": False,
                    "roi_tracking": False,
                    "warmup_progress": 0.0,
                    "next_update_in": None,
                    "face_lock_seconds": 0.0,
                    "frame_age_ms": frame_age_ms,
                    "held_ticks": 0,
                    "peak_ratio": 0.0,
                    "raw_signal": [],
                    "processed_signal": [],
                    "bpm_history": [],
                }

            display_state = s.display_state
            bpm = int(round(s.bpm)) if (display_state == "live" and s.bpm is not None) else None

            return {
                "running": self._running,
                "camera_status": self._camera_status,
                "camera_index": self._camera_index,
                "error": self._error_message,
                "display_state": display_state,
                "display_text": s.display_text,
                "bpm": bpm,
                "raw_bpm": s.raw_bpm,
                "confidence": s.confidence,
                "signal_quality": s.signal_quality,
                "signal_valid": display_state == "live" and bpm is not None,
                "status_message": s.status_message,
                "face_detected": s.face_detected,
                "roi_tracking": s.roi_tracking,
                "warmup_progress": round(s.warmup_progress, 2),
                "next_update_in": s.next_update_in,
                "face_lock_seconds": s.face_lock_seconds,
                "frame_age_ms": frame_age_ms,
                "held_ticks": s.held_ticks,
                "peak_ratio": s.peak_ratio,
                "raw_signal": s.raw_signal,
                "processed_signal": s.processed_signal,
                "bpm_history": s.bpm_history,
            }

    def get_latest_jpeg(self) -> Optional[bytes]:
        """Return latest annotated JPEG frame."""
        with self._lock:
            return self._latest_jpeg

    def get_frame_seq(self) -> int:
        """Return monotonically increasing encoded-frame sequence number."""
        with self._lock:
            return self._frame_seq

    @staticmethod
    def list_cameras(max_index: int = 4) -> List[int]:
        """Probe available camera indices."""
        available = []
        for idx in range(max_index):
            cap = (
                cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if hasattr(cv2, "CAP_DSHOW")
                else cv2.VideoCapture(idx)
            )
            if cap is not None and cap.isOpened():
                available.append(idx)
                cap.release()
        return available

    def _release_camera(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def _capture_loop(self, session_id: int) -> None:
        cap = None
        try:
            if not self._tracker.detector_available:
                with self._lock:
                    if self._session_id == session_id:
                        msg = self._tracker.detector_error or "Face detector unavailable."
                        self._reset_to_inactive_state(
                            camera_status="error",
                            status_message=msg,
                            error_message=msg,
                            display_state="camera_error",
                            display_text="NO SIGNAL",
                        )
                return

            backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else 0
            cap = cv2.VideoCapture(self._camera_index, backend)
            if not cap.isOpened():
                cap = cv2.VideoCapture(self._camera_index)

            if not cap.isOpened():
                with self._lock:
                    if self._session_id == session_id:
                        msg = (
                            f"Unable to open camera {self._camera_index}. "
                            "Check webcam connection and permissions."
                        )
                        self._reset_to_inactive_state(
                            camera_status="error",
                            status_message=msg,
                            error_message=msg,
                            display_state="camera_error",
                            display_text="NO SIGNAL",
                        )
                return

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
            if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            start_mono = time.monotonic()
            with self._lock:
                if self._session_id != session_id or not self._running:
                    return
                self._cap = cap
                self._camera_status = "active"
                self._display_state = "no_face"
                self._last_frame_monotonic = start_mono
                self._latest_state = self._build_inactive_state(
                    status_message="No face detected. Face the camera.",
                    display_state="no_face",
                    display_text="NO FACE DETECTED",
                )

            consecutive_read_fails = 0
            prev_frame: Optional[np.ndarray] = None
            bad_frame_since: Optional[float] = None

            while True:
                with self._lock:
                    if not self._running or self._session_id != session_id:
                        break

                ret, frame = cap.read()
                now = time.monotonic()

                if not ret or frame is None:
                    consecutive_read_fails += 1
                    if consecutive_read_fails > READ_FAIL_TOLERANCE:
                        with self._lock:
                            if self._session_id == session_id:
                                msg = "Camera disconnected / unavailable."
                                self._reset_to_inactive_state(
                                    camera_status="error",
                                    status_message=msg,
                                    error_message=msg,
                                    display_state="camera_error",
                                    display_text="NO SIGNAL",
                                )
                        break
                    time.sleep(0.02)
                    continue

                consecutive_read_fails = 0

                mean_gray = float(np.mean(cv2.mean(frame)[:3]))
                is_black = mean_gray < BLACK_FRAME_MEAN_THRESHOLD
                is_frozen = (
                    prev_frame is not None
                    and frame.shape == prev_frame.shape
                    and np.array_equal(frame, prev_frame)
                )
                prev_frame = frame.copy()

                if is_black or is_frozen:
                    if bad_frame_since is None:
                        bad_frame_since = now
                    if (now - bad_frame_since) >= BAD_FRAME_DURATION_SECONDS:
                        self._tracker.reset()
                        self._estimator.reset()
                        with self._lock:
                            if self._session_id != session_id or not self._running:
                                break
                            self._last_frame_monotonic = now
                            self._display_state = "no_signal"
                            self._latest_jpeg = None
                            self._latest_state = self._build_inactive_state(
                                status_message="No video signal from camera.",
                                display_state="no_signal",
                                display_text="NO SIGNAL",
                                signal_quality="poor",
                            )
                    else:
                        with self._lock:
                            if self._session_id == session_id and self._running:
                                self._last_frame_monotonic = now
                    time.sleep(0.01)
                    continue

                bad_frame_since = None

                roi_result = self._tracker.process_frame(frame)
                hr_state = self._estimator.update(now, roi_result)

                annotated = self._draw_overlays(frame, roi_result)
                ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
                jpeg_bytes = buf.tobytes() if ok else None

                with self._lock:
                    if self._session_id != session_id or not self._running:
                        break
                    self._last_frame_monotonic = now
                    self._latest_state = hr_state
                    self._display_state = hr_state.display_state
                    if jpeg_bytes is not None:
                        self._latest_jpeg = jpeg_bytes
                        self._frame_seq += 1

                time.sleep(0.005)
        except Exception as exc:
            with self._lock:
                if self._session_id == session_id:
                    msg = f"Camera processing error: {exc}"
                    self._reset_to_inactive_state(
                        camera_status="error",
                        status_message=msg,
                        error_message=msg,
                        display_state="camera_error",
                        display_text="NO SIGNAL",
                    )
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            with self._lock:
                if self._session_id == session_id:
                    self._cap = None

    @staticmethod
    def _draw_overlays(frame: np.ndarray, roi_result) -> np.ndarray:
        out = frame.copy()
        if roi_result.detected and roi_result.face_box is not None:
            fx, fy, fw, fh = roi_result.face_box
            color = (16, 185, 129) if not roi_result.excessive_motion else (0, 165, 255)
            cv2.rectangle(out, (fx, fy), (fx + fw, fy + fh), color, 2)
            cv2.putText(
                out,
                "FACE",
                (fx, max(18, fy - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
            roi_names = getattr(roi_result, "roi_names", [])
            for idx, (rx, ry, rw, rh) in enumerate(roi_result.roi_boxes):
                cv2.rectangle(out, (rx, ry), (rx + rw, ry + rh), (248, 189, 56), 1)
                label = roi_names[idx] if idx < len(roi_names) else f"ROI {idx + 1}"
                cv2.putText(
                    out,
                    label,
                    (rx, max(14, ry - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (248, 189, 56),
                    1,
                    cv2.LINE_AA,
                )
        else:
            cv2.rectangle(out, (0, 0), (out.shape[1], 34), (15, 23, 42), -1)
            cv2.putText(
                out,
                "NO FACE DETECTED",
                (14, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (148, 163, 184),
                2,
                cv2.LINE_AA,
            )
        return out
