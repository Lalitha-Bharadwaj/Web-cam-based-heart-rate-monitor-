"""Face detection, deadband ROI locking, and skin-masked multi-ROI extraction."""

from collections import deque
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple
import cv2
import numpy as np

from backend.config import (
    FACE_DETECT_STRIDE,
    FACE_DETECT_WIDTH,
    FACE_PERSIST_MIN,
    FACE_PERSIST_WINDOW,
    MAX_LOST_FRAMES,
    MAX_MOTION_FRAC,
    ROI_DEADBAND_CONFIRM,
    ROI_DEADBAND_FRAC,
    ROI_EMA_ALPHA,
    ROI_MIN_SKIN_RATIO,
    ROI_VARIANCE_MIN,
    SKIN_RATIO_MIN,
)

ROI_DEFINITIONS = (
    # Interior skin ROIs verified on live frame: clears hairline and ear shadows
    ("FOREHEAD", 0.28, 0.07, 0.44, 0.14),
    ("L CHEEK", 0.15, 0.48, 0.24, 0.20),
    ("R CHEEK", 0.61, 0.48, 0.24, 0.20),
)


@dataclass
class FaceROIResult:
    """Result of face detection and ROI extraction for a single frame."""

    detected: bool
    face_box: Optional[Tuple[int, int, int, int]]
    roi_boxes: List[Tuple[int, int, int, int]]
    rgb_means: Optional[Tuple[float, float, float]]
    brightness: float
    motion_px: float
    excessive_motion: bool
    roi_names: List[str] = field(default_factory=list)
    per_roi_rgb: Dict[str, Optional[Tuple[float, float, float]]] = field(default_factory=dict)
    per_roi_skin_ratio: Dict[str, float] = field(default_factory=dict)
    per_roi_brightness: Dict[str, float] = field(default_factory=dict)
    motion_frac: float = 0.0
    skin_ratio: float = 0.0


class FaceTracker:
    """Detects faces using Haar cascades with deadband ROI lock and skin validation."""

    def __init__(
        self,
        ema_alpha: float = ROI_EMA_ALPHA,
        max_lost_frames: int = MAX_LOST_FRAMES,
        cascade_path: Optional[str] = None,
    ):
        self.ema_alpha = ema_alpha
        self.max_lost_frames = max_lost_frames

        self.face_cascade = None
        self.detector_available = False
        self.detector_error: Optional[str] = None
        self._clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self._load_cascade(cascade_path)

        self._frame_count = 0
        self._frames_since_detect = 0
        self._locked_box: Optional[np.ndarray] = None
        self._prev_raw_center: Optional[np.ndarray] = None
        self._deadband_exceed_count = 0
        self._detect_history: Deque[bool] = deque(maxlen=FACE_PERSIST_WINDOW)
        self._lost_frames = 0
        self._last_detect_hit = False
        self._last_motion_px = 0.0
        self._last_motion_frac = 0.0
        self._last_excessive_motion = False

    def _load_cascade(self, explicit_path: Optional[str]) -> None:
        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        if cascade_cls is None and hasattr(cv2, "objdetect"):
            cascade_cls = getattr(cv2.objdetect, "CascadeClassifier", None)

        if cascade_cls is None:
            self.detector_error = "Face detector unavailable."
            return

        candidates: List[str] = []
        if explicit_path is not None:
            candidates.append(explicit_path)
        else:
            if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
                candidates.append(
                    os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
                )
            cv2_file = getattr(cv2, "__file__", None)
            if cv2_file:
                candidates.append(
                    str(Path(cv2_file).resolve().parent / "data" / "haarcascade_frontalface_default.xml")
                )

        def _try_paths(paths: List[str]) -> bool:
            for path in paths:
                if not path or not os.path.isfile(path):
                    continue
                clf = cascade_cls(path)
                if clf is not None and not clf.empty():
                    self.face_cascade = clf
                    self.detector_available = True
                    self.detector_error = None
                    return True
            return False

        if _try_paths(candidates):
            return

        if explicit_path is None and hasattr(cv2, "samples") and hasattr(cv2.samples, "findFile"):
            sample_paths: List[str] = []
            for sample_name in (
                "haarcascades/haarcascade_frontalface_default.xml",
                "haarcascade_frontalface_default.xml",
            ):
                try:
                    found = cv2.samples.findFile(sample_name, False)
                    if found:
                        sample_paths.append(found)
                except Exception:
                    pass
            if _try_paths(sample_paths):
                return

        self.face_cascade = None
        self.detector_available = False
        self.detector_error = "Face detector unavailable."

    def reset(self) -> None:
        """Reset tracking state."""
        self._frame_count = 0
        self._frames_since_detect = 0
        self._locked_box = None
        self._prev_raw_center = None
        self._deadband_exceed_count = 0
        self._detect_history.clear()
        self._lost_frames = 0
        self._last_detect_hit = False
        self._last_motion_px = 0.0
        self._last_motion_frac = 0.0
        self._last_excessive_motion = False

    def _empty_result(self, brightness: float) -> FaceROIResult:
        return FaceROIResult(
            detected=False,
            face_box=None,
            roi_boxes=[],
            rgb_means=None,
            brightness=brightness,
            motion_px=0.0,
            excessive_motion=False,
        )

    def _detect_largest_face(self, gray_raw: np.ndarray) -> Optional[np.ndarray]:
        fh, fw = gray_raw.shape[:2]
        if fw > FACE_DETECT_WIDTH:
            scale = FACE_DETECT_WIDTH / float(fw)
            det_w = FACE_DETECT_WIDTH
            det_h = max(1, int(round(fh * scale)))
            small_gray = cv2.resize(gray_raw, (det_w, det_h), interpolation=cv2.INTER_AREA)
        else:
            scale = 1.0
            small_gray = gray_raw

        small_eq = self._clahe.apply(small_gray)
        min_dim = max(30, int(round(80 * scale)))
        faces = self.face_cascade.detectMultiScale(
            small_eq,
            scaleFactor=1.10,
            minNeighbors=4,
            minSize=(min_dim, min_dim),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(faces) == 0:
            return None

        x, y, w, h = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        inv_scale = 1.0 / scale
        return np.array(
            [x * inv_scale, y * inv_scale, w * inv_scale, h * inv_scale],
            dtype=np.float64,
        )

    def process_frame(self, frame_bgr: np.ndarray) -> FaceROIResult:
        """Detect face, apply deadband lock, and extract skin-masked forehead + cheek RGB."""
        gray_raw = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        frame_brightness = float(np.mean(gray_raw))

        if not self.detector_available or self.face_cascade is None:
            return self._empty_result(frame_brightness)

        run_detect = (self._frame_count % FACE_DETECT_STRIDE == 0) or (self._locked_box is None)
        self._frame_count += 1
        self._frames_since_detect += 1

        if run_detect:
            raw_box = self._detect_largest_face(gray_raw)
            hit = raw_box is not None
            self._detect_history.append(hit)
            self._last_detect_hit = hit

            if hit:
                self._lost_frames = 0
                raw_center = np.array(
                    [raw_box[0] + raw_box[2] / 2.0, raw_box[1] + raw_box[3] / 2.0],
                    dtype=np.float64,
                )
                if self._prev_raw_center is not None:
                    elapsed_frames = max(1, self._frames_since_detect)
                    motion_px = float(np.linalg.norm(raw_center - self._prev_raw_center)) / float(
                        elapsed_frames
                    )
                    ref_w = float(self._locked_box[2]) if self._locked_box is not None else float(raw_box[2])
                    motion_frac = motion_px / max(1.0, ref_w)
                    excessive = motion_frac > MAX_MOTION_FRAC
                else:
                    motion_px = 0.0
                    motion_frac = 0.0
                    excessive = False

                self._frames_since_detect = 0
                self._prev_raw_center = raw_center
                self._last_motion_px = motion_px
                self._last_motion_frac = motion_frac
                self._last_excessive_motion = excessive

                if self._locked_box is None:
                    self._locked_box = raw_box.copy()
                    self._deadband_exceed_count = 0
                else:
                    locked_center = np.array(
                        [
                            self._locked_box[0] + self._locked_box[2] / 2.0,
                            self._locked_box[1] + self._locked_box[3] / 2.0,
                        ],
                        dtype=np.float64,
                    )
                    shift = float(np.linalg.norm(raw_center - locked_center))
                    if shift > ROI_DEADBAND_FRAC * float(self._locked_box[2]):
                        self._deadband_exceed_count += 1
                        if self._deadband_exceed_count >= ROI_DEADBAND_CONFIRM:
                            self._locked_box = (
                                self.ema_alpha * raw_box
                                + (1.0 - self.ema_alpha) * self._locked_box
                            )
                    else:
                        self._deadband_exceed_count = 0
            else:
                self._lost_frames += 1
        elif not self._last_detect_hit:
            self._lost_frames += 1

        if self._lost_frames > self.max_lost_frames:
            self.reset()
            return self._empty_result(frame_brightness)

        if self._locked_box is None or sum(self._detect_history) < FACE_PERSIST_MIN:
            return self._empty_result(frame_brightness)

        fh, fw = frame_bgr.shape[:2]
        sx, sy, sw, sh = [int(round(v)) for v in self._locked_box]
        sx = max(0, min(sx, fw - 1))
        sy = max(0, min(sy, fh - 1))
        sw = max(1, min(sw, fw - sx))
        sh = max(1, min(sh, fh - sy))

        roi_boxes: List[Tuple[int, int, int, int]] = []
        roi_names: List[str] = []
        per_roi_rgb: Dict[str, Optional[Tuple[float, float, float]]] = {}
        per_roi_skin_ratio: Dict[str, float] = {}
        per_roi_brightness: Dict[str, float] = {}

        valid_rgbs: List[Tuple[float, float, float]] = []
        valid_brightness_vals: List[float] = []
        brightness_vals: List[float] = []
        variances: List[float] = []
        total_skin_px = 0
        total_roi_px = 0

        for name, fx_off, fy_off, fw_frac, fh_frac in ROI_DEFINITIONS:
            rx1 = max(0, sx + int(round(fx_off * sw)))
            ry1 = max(0, sy + int(round(fy_off * sh)))
            rx2 = min(fw, rx1 + max(1, int(round(fw_frac * sw))))
            ry2 = min(fh, ry1 + max(1, int(round(fh_frac * sh))))
            if rx2 <= rx1 or ry2 <= ry1:
                continue

            roi_boxes.append((rx1, ry1, rx2 - rx1, ry2 - ry1))
            roi_names.append(name)

            patch = frame_bgr[ry1:ry2, rx1:rx2]
            gray_patch = gray_raw[ry1:ry2, rx1:rx2]
            roi_bright = float(np.mean(gray_patch))
            roi_var = float(np.var(gray_patch))

            ycrcb = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
            y_ch = ycrcb[:, :, 0]
            cr = ycrcb[:, :, 1]
            cb = ycrcb[:, :, 2]
            skin_mask = (
                (y_ch >= 15)
                & (y_ch <= 245)
                & (cr >= 124)
                & (cr <= 178)
                & (cb >= 75)
                & (cb <= 136)
                & ((cr.astype(np.int16) - cb.astype(np.int16)) >= -5)
            )

            skin_count = int(np.sum(skin_mask))
            area = int(skin_mask.size)
            skin_ratio = float(skin_count / max(1, area))

            total_skin_px += skin_count
            total_roi_px += area
            per_roi_skin_ratio[name] = skin_ratio
            per_roi_brightness[name] = roi_bright
            brightness_vals.append(roi_bright)
            variances.append(roi_var)

            if skin_count >= 10 and skin_ratio >= ROI_MIN_SKIN_RATIO:
                # When ROI is already >=85% skin, average all non-extreme pixels to avoid
                # frame-to-frame YCrCb boundary-mask quantization jitter.
                avg_mask = ((y_ch >= 15) & (y_ch <= 245)) if skin_ratio >= 0.85 else skin_mask
                if not np.any(avg_mask):
                    avg_mask = skin_mask
                skin_bgr = patch[avg_mask]
                mean_bgr = np.mean(skin_bgr, axis=0)
                rgb = (float(mean_bgr[2]), float(mean_bgr[1]), float(mean_bgr[0]))
                per_roi_rgb[name] = rgb
                valid_rgbs.append(rgb)
                valid_brightness_vals.append(roi_bright)
            else:
                per_roi_rgb[name] = None

        combined_skin_ratio = float(total_skin_px / max(1, total_roi_px))
        combined_var = float(np.mean(variances)) if variances else 0.0
        combined_brightness = (
            float(np.mean(valid_brightness_vals))
            if valid_brightness_vals
            else (float(np.mean(brightness_vals)) if brightness_vals else frame_brightness)
        )

        if (
            not valid_rgbs
            or combined_skin_ratio < SKIN_RATIO_MIN
            or combined_var < ROI_VARIANCE_MIN
        ):
            return FaceROIResult(
                detected=False,
                face_box=None,
                roi_boxes=[],
                rgb_means=None,
                brightness=combined_brightness,
                motion_px=self._last_motion_px,
                excessive_motion=self._last_excessive_motion,
                per_roi_skin_ratio=per_roi_skin_ratio,
                per_roi_brightness=per_roi_brightness,
                motion_frac=self._last_motion_frac,
                skin_ratio=combined_skin_ratio,
            )

        rgb_arr = np.asarray(valid_rgbs, dtype=np.float64)
        mean_rgb = (
            float(np.mean(rgb_arr[:, 0])),
            float(np.mean(rgb_arr[:, 1])),
            float(np.mean(rgb_arr[:, 2])),
        )

        return FaceROIResult(
            detected=True,
            face_box=(sx, sy, sw, sh),
            roi_boxes=roi_boxes,
            rgb_means=mean_rgb,
            brightness=combined_brightness,
            motion_px=self._last_motion_px,
            excessive_motion=self._last_excessive_motion,
            roi_names=roi_names,
            per_roi_rgb=per_roi_rgb,
            per_roi_skin_ratio=per_roi_skin_ratio,
            per_roi_brightness=per_roi_brightness,
            motion_frac=self._last_motion_frac,
            skin_ratio=combined_skin_ratio,
        )
