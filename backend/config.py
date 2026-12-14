"""Application configuration for Webcam Heart Rate Monitor."""

import os

# Server settings
HOST = os.getenv("HR_HOST", "127.0.0.1")
PORT = int(os.getenv("HR_PORT", "8000"))

# Camera settings
DEFAULT_CAMERA_INDEX = int(os.getenv("HR_CAMERA_INDEX", "0"))
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
TARGET_FPS = 30.0

# Physiological frequency range (42 - 180 BPM)
MIN_BPM = 42.0
MAX_BPM = 180.0
MIN_HZ = MIN_BPM / 60.0
MAX_HZ = MAX_BPM / 60.0

# Signal processing parameters
WINDOW_SECONDS = 12.0          # Sliding window duration for FFT
WARMUP_SECONDS = 6.0           # Minimum valid signal duration before reporting BPM
MIN_SAMPLES_FOR_FFT = 64       # Minimum resampled points required
ESTIMATION_INTERVAL_SECONDS = 0.5  # Rate-limit FFT updates to reduce jitter
SIGNAL_HISTORY_POINTS = 150    # Number of points sent to frontend chart
BPM_HISTORY_POINTS = 60        # Number of BPM readings kept in history

# Quality & artifact thresholds
MIN_BRIGHTNESS = 40.0          # Below this -> insufficient lighting
MAX_BRIGHTNESS = 235.0         # Above this -> overexposed
MAX_MOTION_PX = 15.0           # Frame-to-frame ROI center shift threshold
MAX_RGB_STEP_JUMP = 8.0        # Reject sudden frame-to-frame RGB jumps (blinks/exposure)
MIN_SNR_QUALITY = 0.22         # Minimum spectral SNR to accept BPM reading
MAX_BPM_JUMP = 20.0            # Max allowed single-step BPM jump without confirmation
BPM_MEDIAN_WINDOW = 7          # Rolling median window for BPM stabilization
CONSISTENCY_TOLERANCE_BPM = 12.0  # Max deviation for consecutive-window consistency
MEASUREMENT_TIMEOUT_SECONDS = 3.0  # Stale measurement expiration timeout
