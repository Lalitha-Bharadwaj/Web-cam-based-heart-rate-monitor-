# Webcam Heart Rate Monitor (MVP)

An experimental, webcam-based remote photoplethysmography (rPPG) heart rate monitoring web application built with **Python (FastAPI, OpenCV, NumPy)** and an **HTML/CSS/JavaScript** dashboard.

> **Disclaimer:** This application is an experimental wellness and educational tool, **not** a medical device. Webcam-derived BPM readings are not clinically validated and must not be used for medical diagnosis or treatment.

---

## Features

- **One-Click Windows Launch:** Double-click `START_APP.bat` to create/activate a virtual environment, install dependencies if needed, start the backend, and open the web dashboard automatically.
- **Deadband-Locked Multi-ROI Tracking:** Detects the user's face using OpenCV Haar cascades (`opencv-python < 5`), applies a 6% deadband ROI lock to eliminate bounding-box jitter, validates skin presence via YCrCb masking + temporal persistence (6 of 8 detection frames), and extracts **forehead, left cheek, and right cheek** skin-only RGB averages.
- **Weighted Multi-ROI POS rPPG:** Resamples samples onto a true 30 Hz uniform grid, runs **Plane-Orthogonal-to-Skin (POS)** per ROI, linearly detrends, bandpass-filters (`0.75–3.0 Hz` / `45–180 BPM` with guard band), fuses ROIs weighted by spectral prominence, and gates estimates using a **peak-to-median spectral ratio (`PEAK_RATIO_MIN = 15.0`)** plus a recent-5 s recency check.
- **5-Second Latched Cadence & Artifact Recovery:**
  - Requires **5.0 s** of continuous validated face lock before the first estimate attempt.
  - Updates/latches the displayed BPM strictly at **5.0 s tick boundaries**.
  - Rolling median + MAD spike clipping recovers automatically from permanent exposure/lighting steps without deadlocking.
  - Immediately clears latched BPM, buffers, and charts if the camera turns off, disconnects/freezes, or the face is lost.
- **Frame Health & Freshness Watchdog:** Tolerates transient read failures, detects black/frozen frames (`no_signal`), and enforces a `FRAME_STALE_SECONDS` watchdog in `/api/status`.

---

## Display States (`display_state`)

The backend computes `display_state` as the single source of truth:

| `display_state` | When | BPM Box | Banner | Heart Icon |
| --- | --- | --- | --- | --- |
| `camera_off` | Monitoring stopped / toggle OFF | **CAMERA OFF** | Camera is off. Press the toggle to start. | Static |
| `starting` | Opening camera | **Starting...** | Initializing camera... | Static |
| `camera_error` | Device missing, disconnected, or detector unavailable | **NO SIGNAL** | Camera disconnected / unavailable. | Static |
| `no_signal` | Stalled, black, or frozen video frames | **NO SIGNAL** | No video signal from camera. | Static |
| `no_face` | No validated face (or non-face object/poster) | **NO FACE DETECTED** | No face detected. Face the camera. | Static |
| `measuring` | Face locked, collecting data or waiting for cleaner tick | **Measuring...** | Hold still. Next update in N s. | Static |
| `poor_signal` | Dim light, glare, motion, or noisy spectrum | **Poor signal** | Specific reason (dim light, motion, glare, noisy signal) | Static |
| `live` | Reliable estimate latched | **Integer BPM** | Measurement successful. Next update in N s. | Beating at BPM |

---

## Project Structure

```text
Web-cam-based-heart-rate-monitor-/
├── backend/
│   ├── app.py                # FastAPI entrypoint & static frontend serving
│   ├── camera.py             # Thread-safe capture, frame health, watchdog & overlays
│   ├── config.py             # Timing, gate, ROI, and camera health thresholds
│   ├── face_detection.py     # Haar face lock, deadband ROI & YCrCb skin masking
│   ├── heart_rate.py         # Session buffers, spike clipping & 5 s latch logic
│   ├── routes.py             # REST API (/api/toggle, /api/status, etc.) & MJPEG
│   └── signal_processing.py  # 30 Hz resampling, multi-ROI POS, bandpass & peak gate
├── frontend/
│   ├── index.html            # Dashboard UI with single camera toggle
│   ├── css/style.css         # Dark-mode styling + text-state typography
│   └── js/app.js             # 250 ms polling, state rendering & canvas charts
├── tests/
│   ├── test_api.py           # FastAPI & /api/toggle endpoint tests
│   ├── test_camera.py        # Mocked camera lifecycle, health & watchdog tests
│   ├── test_heart_rate.py    # 5 s warm-up & quality gating unit tests
│   ├── test_robustness.py    # Synthetic noise, exposure step & cadence benchmarks
│   └── test_signal_processing.py # Synthetic rPPG & resampling tests
├── Heart measurer/           # Original standalone OpenCV script preserved
├── requirements.txt
├── START_APP.bat             # One-click Windows 10/11 launcher
├── .env.example
└── .gitignore
```

---

## System Requirements & Quick Start

- **OS:** Windows 10/11 (for `START_APP.bat`; backend also runs on macOS/Linux)
- **Python:** Python 3.10+
- **Hardware:** Working webcam and adequate front-facing lighting

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m backend.app
```

Set `HR_DEBUG=1` in the environment to log per-tick peak ratio and ROI weight diagnostics.

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Health check (`{"status": "ok"}`) |
| `GET` | `/api/status` | Camera status, `display_state`, `display_text`, `bpm` (int or null), `next_update_in`, `face_lock_seconds`, `frame_age_ms`, `held_ticks`, and signal arrays |
| `POST` | `/api/toggle?camera_index=0` | Toggle webcam monitoring on or off |
| `POST` | `/api/start?camera_index=0` | Start webcam capture and processing |
| `POST` | `/api/stop` | Stop webcam capture and release camera |
| `POST` | `/api/restart?camera_index=0` | Restart webcam capture |
| `POST` | `/api/reset` | Clear signal buffers and reset measurement |
| `GET` | `/api/cameras` | List available camera indices |
| `GET` | `/api/video_feed` | MJPEG stream of annotated webcam frames |

---

## Configuration (`backend/config.py`)

Key parameters:
- **Timing & Window:** `FIRST_ESTIMATE_SECONDS = 5.0`, `ESTIMATE_INTERVAL_SECONDS = 5.0`, `MAX_WINDOW_SECONDS = 15.0`
- **Frequency Range:** `MIN_BPM = 45.0`, `MAX_BPM = 180.0`
- **Quality & Latch:** `PEAK_RATIO_MIN = 15.0`, `RECENT_PEAK_RATIO_MIN = 4.0`, `MAX_JUMP_BPM = 8.0`, `JUMP_CONFIRM_BPM = 5.0`, `MAX_HELD_TICKS = 2`
- **Face & ROI:** `FACE_PERSIST_MIN = 6`, `FACE_PERSIST_WINDOW = 8`, `SKIN_RATIO_MIN = 0.35`, `ROI_DEADBAND_FRAC = 0.06`, `MAX_MOTION_FRAC = 0.04`
- **Camera Watchdog:** `FRAME_STALE_SECONDS = 1.5`, `READ_FAIL_TOLERANCE = 15`

---

## Running Tests

```powershell
python -m pytest -v
```

---

## Honest Accuracy Note & Known Limitations

- **5-second vs. 10–15-second window tradeoff:** A 5-second window contains only ~6 heartbeats and cannot separate a real pulse from motion/sensor noise as reliably as a 10–15 second window. Therefore, the first estimation attempt happens at **5.0 s** with a **5.0 s** tick cadence while the analysis window grows up to **15.0 s** (`MAX_WINDOW_SECONDS`). In clean front-lit conditions the first BPM typically latches at **5–10 s** (sometimes **10–15 s**); in poor conditions the app stays on `Measuring...` or `Poor signal` rather than guessing.
- **Lighting & skin-tone sensitivity:** Dim rooms, strong backlighting, flickering LEDs, or overexposed glare degrade rPPG SNR and YCrCb skin validation.
- **Motion & compression:** Head movement, talking, and webcam video compression introduce artifacts; the system pauses updates or drops latched readings when quality fails.
- **Not a medical device:** All readings are experimental and must not be used for clinical decisions.
