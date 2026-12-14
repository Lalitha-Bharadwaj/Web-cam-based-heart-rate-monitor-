"""Thread-safe webcam manager and background heart-rate processing loop."""

import threading
import time
from typing import Dict, List, Optional
import cv2
import numpy as np

from backend.config import DEFAULT_CAMERA_INDEX, FRAME_HEIGHT, FRAME_WIDTH, TARGET_FPS
from backend.face_detection import FaceTracker
from backend.heart_rate import HeartRateEstimator, HeartRateState


class CameraManager:
    """Manages webcam capture, face/ROI overlay rendering, and heart rate estimation."""

    def __init__(self):
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._camera_index: int = DEFAULT_CAMERA_INDEX
        self._camera_status: str = "stopped"  # stopped, initializing, active, error
        self._error_message: Optional[str] = None

        self._tracker = FaceTracker()
        self._estimator = HeartRateEstimator()
        self._latest_jpeg: Optional[bytes] = None
        self._latest_state: HeartRateState = HeartRateState(
            bpm=None,
            raw_bpm=None,
            confidence=0.0,
            signal_quality="unknown",
            status_message="Ready. Click Start Monitoring to begin.",
            face_detected=False,
            roi_tracking=False,
            warmup_progress=0.0,
            raw_signal=[],
            processed_signal=[],
            bpm_history=[],
        )

    def start(self, camera_index: Optional[int] = None) -> Dict[str, object]:
        """Start webcam capture and processing thread."""
        with self._lock:
            if camera_index is not None:
                self._camera_index = camera_index
            if self._running:
                return {"ok": True, "message": "Monitoring already running."}

            self._camera_status = "initializing"
            self._error_message = None
            self._tracker.reset()
            self._estimator.reset()
            self._latest_state = HeartRateState(
                bpm=None,
                raw_bpm=None,
                confidence=0.0,
                signal_quality="unknown",
                status_message="Initializing camera...",
                face_detected=False,
                roi_tracking=False,
                warmup_progress=0.0,
                raw_signal=[],
                processed_signal=[],
                bpm_history=[],
            )
            self._running = True
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()
            return {"ok": True, "message": "Camera initialization started."}

    def stop(self) -> Dict[str, object]:
        """Stop webcam capture and release resources."""
        with self._lock:
            self._running = False
            thread = self._thread
            self._thread = None

        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

        with self._lock:
            self._release_camera()
            self._camera_status = "stopped"
            self._latest_jpeg = None
            self._latest_state = HeartRateState(
                bpm=None,
                raw_bpm=None,
                confidence=0.0,
                signal_quality="unknown",
                status_message="Monitoring stopped.",
                face_detected=False,
                roi_tracking=False,
                warmup_progress=0.0,
                raw_signal=[],
                processed_signal=[],
                bpm_history=list(self._estimator.bpm_history),
            )
        return {"ok": True, "message": "Monitoring stopped."}

    def restart(self, camera_index: Optional[int] = None) -> Dict[str, object]:
        """Restart webcam capture."""
        self.stop()
        return self.start(camera_index=camera_index)

    def reset_measurement(self) -> Dict[str, object]:
        """Reset signal buffers without stopping the camera."""
        with self._lock:
            self._tracker.reset()
            self._estimator.reset()
        return {"ok": True, "message": "Measurement reset."}

    def get_status(self) -> Dict[str, object]:
        """Return current camera and heart-rate state as a JSON-serializable dict."""
        with self._lock:
            s = self._latest_state
            return {
                "running": self._running,
                "camera_status": self._camera_status,
                "camera_index": self._camera_index,
                "error": self._error_message,
                "bpm": s.bpm,
                "raw_bpm": s.raw_bpm,
                "confidence": s.confidence,
                "signal_quality": s.signal_quality,
                "status_message": s.status_message,
                "face_detected": s.face_detected,
                "roi_tracking": s.roi_tracking,
                "warmup_progress": round(s.warmup_progress, 2),
                "raw_signal": s.raw_signal,
                "processed_signal": s.processed_signal,
                "bpm_history": s.bpm_history,
            }

    def get_latest_jpeg(self) -> Optional[bytes]:
        """Return latest annotated JPEG frame."""
        with self._lock:
            return self._latest_jpeg

    @staticmethod
    def list_cameras(max_index: int = 4) -> List[int]:
        """Probe available camera indices."""
        available = []
        for idx in range(max_index):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(idx)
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

    def _capture_loop(self) -> None:
        cap = None
        try:
            backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else 0
            cap = cv2.VideoCapture(self._camera_index, backend)
            if not cap.isOpened():
                cap = cv2.VideoCapture(self._camera_index)

            if not cap.isOpened():
                with self._lock:
                    self._camera_status = "error"
                    self._error_message = (
                        f"Unable to open camera {self._camera_index}. "
                        "Check webcam connection and permissions."
                    )
                    self._latest_state.status_message = self._error_message
                    self._running = False
                return

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

            with self._lock:
                self._cap = cap
                self._camera_status = "active"
                self._latest_state.status_message = "Detecting face..."

            while True:
                with self._lock:
                    if not self._running:
                        break

                ret, frame = cap.read()
                if not ret or frame is None:
                    with self._lock:
                        self._camera_status = "error"
                        self._error_message = "Camera disconnected or failed to return frames."
                        self._latest_state.status_message = self._error_message
                        self._running = False
                    break

                now = time.monotonic()
                roi_result = self._tracker.process_frame(frame)
                hr_state = self._estimator.update(now, roi_result)

                annotated = self._draw_overlays(frame, roi_result, hr_state)
                ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
                jpeg_bytes = buf.tobytes() if ok else None

                with self._lock:
                    self._latest_state = hr_state
                    if jpeg_bytes is not None:
                        self._latest_jpeg = jpeg_bytes

                time.sleep(0.005)
        except Exception as exc:
            with self._lock:
                self._camera_status = "error"
                self._error_message = f"Camera processing error: {exc}"
                self._latest_state.status_message = self._error_message
                self._running = False
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            with self._lock:
                self._cap = None

    @staticmethod
    def _draw_overlays(
        frame: np.ndarray, roi_result, hr_state: HeartRateState
    ) -> np.ndarray:
        out = frame.copy()
        if roi_result.detected and roi_result.face_box is not None:
            fx, fy, fw, fh = roi_result.face_box
            color = (16, 185, 129) if not roi_result.excessive_motion else (0, 165, 255)
            cv2.rectangle(out, (fx, fy), (fx + fw, fy + fh), color, 2)
            for rx, ry, rw, rh in roi_result.roi_boxes:
                cv2.rectangle(out, (rx, ry), (rx + rw, ry + rh), (56, 189, 248), 1)
        return out
