"""Face detection and stabilized facial ROI extraction."""

from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np

from backend.config import MAX_MOTION_PX


@dataclass
class FaceROIResult:
    """Result of face detection and ROI extraction for a single frame."""
    detected: bool
    face_box: Optional[Tuple[int, int, int, int]]  # (x, y, w, h)
    roi_boxes: list  # List of (x, y, w, h) for forehead/cheeks
    rgb_means: Optional[Tuple[float, float, float]]  # (R, G, B)
    brightness: float
    motion_px: float
    excessive_motion: bool


class FaceTracker:
    """Detects faces using Haar cascades and stabilizes ROI across frames."""

    def __init__(self, ema_alpha: float = 0.35, max_lost_frames: int = 8):
        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        if cascade_cls is None and hasattr(cv2, "objdetect"):
            cascade_cls = getattr(cv2.objdetect, "CascadeClassifier", None)

        self.face_cascade = None
        if cascade_cls is not None and hasattr(cv2, "data"):
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            clf = cascade_cls(cascade_path)
            if not clf.empty():
                self.face_cascade = clf

        self.ema_alpha = ema_alpha
        self.max_lost_frames = max_lost_frames
        self.smoothed_box: Optional[np.ndarray] = None
        self.prev_center: Optional[np.ndarray] = None
        self.lost_frames = 0

    def reset(self) -> None:
        """Reset tracking state."""
        self.smoothed_box = None
        self.prev_center = None
        self.lost_frames = 0

    def process_frame(self, frame_bgr: np.ndarray) -> FaceROIResult:
        """Detect face, stabilize bounding box, and extract forehead + cheek RGB means."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        if self.face_cascade is not None:
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.15,
                minNeighbors=5,
                minSize=(80, 80),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
        else:
            fh, fw = frame_bgr.shape[:2]
            faces = [(fw // 4, fh // 6, fw // 2, int(fh * 0.65))]

        if len(faces) > 0:
            # Pick largest face
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            raw_box = np.array([x, y, w, h], dtype=np.float64)
            if self.smoothed_box is None:
                self.smoothed_box = raw_box
            else:
                self.smoothed_box = (
                    self.ema_alpha * raw_box + (1.0 - self.ema_alpha) * self.smoothed_box
                )
            self.lost_frames = 0
        else:
            self.lost_frames += 1
            if self.lost_frames > self.max_lost_frames or self.smoothed_box is None:
                self.smoothed_box = None
                self.prev_center = None
                return FaceROIResult(
                    detected=False,
                    face_box=None,
                    roi_boxes=[],
                    rgb_means=None,
                    brightness=float(np.mean(gray)),
                    motion_px=0.0,
                    excessive_motion=False,
                )

        sx, sy, sw, sh = [int(round(v)) for v in self.smoothed_box]
        fh, fw = frame_bgr.shape[:2]
        sx = max(0, min(sx, fw - 1))
        sy = max(0, min(sy, fh - 1))
        sw = max(1, min(sw, fw - sx))
        sh = max(1, min(sh, fh - sy))

        center = np.array([sx + sw / 2.0, sy + sh / 2.0], dtype=np.float64)
        motion_px = 0.0
        if self.prev_center is not None:
            motion_px = float(np.linalg.norm(center - self.prev_center))
        self.prev_center = center
        excessive_motion = motion_px > MAX_MOTION_PX

        # Forehead ROI (avoids hair at top and eyes below)
        forehead = (
            sx + int(0.28 * sw),
            sy + int(0.10 * sh),
            max(1, int(0.44 * sw)),
            max(1, int(0.16 * sh)),
        )
        # Left & right cheek ROIs (avoids eyes, nose bridge, mouth)
        left_cheek = (
            sx + int(0.16 * sw),
            sy + int(0.52 * sh),
            max(1, int(0.20 * sw)),
            max(1, int(0.18 * sh)),
        )
        right_cheek = (
            sx + int(0.64 * sw),
            sy + int(0.52 * sh),
            max(1, int(0.20 * sw)),
            max(1, int(0.18 * sh)),
        )

        roi_boxes = [forehead, left_cheek, right_cheek]
        r_vals, g_vals, b_vals = [], [], []
        gray_vals = []

        for rx, ry, rw, rh in roi_boxes:
            rx2 = min(fw, rx + rw)
            ry2 = min(fh, ry + rh)
            rx1 = max(0, rx)
            ry1 = max(0, ry)
            if rx2 <= rx1 or ry2 <= ry1:
                continue
            patch = frame_bgr[ry1:ry2, rx1:rx2]
            b_mean, g_mean, r_mean, _ = cv2.mean(patch)
            r_vals.append(r_mean)
            g_vals.append(g_mean)
            b_vals.append(b_mean)
            gray_vals.append(float(np.mean(gray[ry1:ry2, rx1:rx2])))

        if not r_vals:
            return FaceROIResult(
                detected=False,
                face_box=(sx, sy, sw, sh),
                roi_boxes=[],
                rgb_means=None,
                brightness=float(np.mean(gray)),
                motion_px=motion_px,
                excessive_motion=excessive_motion,
            )

        rgb_means = (
            float(np.mean(r_vals)),
            float(np.mean(g_vals)),
            float(np.mean(b_vals)),
        )
        brightness = float(np.mean(gray_vals))

        return FaceROIResult(
            detected=True,
            face_box=(sx, sy, sw, sh),
            roi_boxes=roi_boxes,
            rgb_means=rgb_means,
            brightness=brightness,
            motion_px=motion_px,
            excessive_motion=excessive_motion,
        )
