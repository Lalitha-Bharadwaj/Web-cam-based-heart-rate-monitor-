# Webcam Heart Rate Monitor (MVP)

An experimental, webcam-based remote photoplethysmography (rPPG) heart rate monitoring web application built with **Python (FastAPI, OpenCV, NumPy)** and a modern **HTML/CSS/JavaScript** dashboard.

> **Disclaimer:** This application is an experimental wellness and educational tool, **not** a medical device. Webcam-derived BPM readings are not clinically validated and must not be used for medical diagnosis or treatment.

---

## Features

- **One-Click Windows Launch:** Double-click `START_APP.bat` to create/activate a virtual environment, install dependencies if needed, start the backend, and open the web dashboard automatically.
- **Stabilized Face & ROI Tracking:** Detects the user's face, smooths bounding boxes across frames, and extracts **forehead and cheek** regions of interest (avoiding eyes, mouth, hair, and background).
- **POS rPPG Signal Processing:** Uses the **Plane-Orthogonal-to-Skin (POS)** algorithm, uniform timestamp resampling, linear detrending, zero-phase FFT bandpass filtering (`0.7–3.0 Hz` / `42–180 BPM`), and parabolic peak interpolation.
- **Signal Quality & Artifact Rejection:** Checks lighting/exposure, detects excessive head motion, enforces a 6-second warm-up period, rejects low-SNR signals, and smooths BPM readings to prevent unrealistic jumps.
- **Live Web Dashboard:** Displays live annotated webcam feed, large BPM readout with animated pulse, warm-up progress, BPM history chart, real-time raw vs. filtered rPPG signal chart, and camera selection.

---

## Project Structure

```text
Web-cam-based-heart-rate-monitor-/
├── backend/
│   ├── app.py                # FastAPI entrypoint & static frontend serving
│   ├── camera.py             # Thread-safe webcam capture & processing loop
│   ├── config.py             # Configurable thresholds & server settings
│   ├── face_detection.py     # Face detection, EMA smoothing & forehead/cheek ROIs
│   ├── heart_rate.py         # Warm-up, quality gating & BPM smoothing
│   ├── routes.py             # REST API & MJPEG video stream endpoints
│   └── signal_processing.py  # Resampling, POS rPPG, bandpass & FFT estimation
├── frontend/
│   ├── index.html            # Responsive dashboard UI
│   ├── css/style.css         # Modern dark-mode styling
│   └── js/app.js             # API polling, controls & HTML5 canvas charts
├── tests/
│   ├── test_api.py           # FastAPI endpoint tests
│   ├── test_heart_rate.py    # Quality gating & warm-up tests
│   └── test_signal_processing.py # Synthetic rPPG signal tests
├── Heart measurer/           # Original standalone OpenCV script preserved
├── requirements.txt
├── START_APP.bat             # One-click Windows 10/11 launcher
├── .env.example
└── .gitignore
```

---

## System Requirements

- **OS:** Windows 10 or Windows 11 (for `START_APP.bat`; backend also runs on macOS/Linux)
- **Python:** Python 3.10+ (tested on Python 3.13)
- **Hardware:** Working webcam and adequate front-facing lighting

---

## Quick Start (Windows)

1. Double-click **`START_APP.bat`** in the repository root.
2. The script will automatically:
   - Verify Python is installed
   - Create `.venv` if it does not exist
   - Install dependencies from `requirements.txt` if missing
   - Start the FastAPI server on `http://127.0.0.1:8000`
   - Open the web dashboard in your default browser
3. To stop the application, press any key in the `START_APP.bat` terminal window.

### Manual Installation & Run

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m backend.app
```

Then open `http://127.0.0.1:8000` in your browser.

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Health check (`{"status": "ok"}`) |
| `GET` | `/api/status` | Current camera status, BPM, quality, and signal arrays |
| `POST` | `/api/start?camera_index=0` | Start webcam capture and processing |
| `POST` | `/api/stop` | Stop webcam capture and release camera |
| `POST` | `/api/restart?camera_index=0` | Restart webcam capture |
| `POST` | `/api/reset` | Clear signal buffers and reset warm-up |
| `GET` | `/api/cameras` | List available camera indices |
| `GET` | `/api/video_feed` | MJPEG stream of annotated webcam frames |

---

## Running Tests

```powershell
python -m pytest -v
```

> **Note on Synthetic Tests:** `tests/test_signal_processing.py` and `tests/test_heart_rate.py` validate the signal-processing pipeline against synthetic sinusoidal RGB signals. Synthetic tests verify algorithm correctness but do **not** establish real-world clinical accuracy.

---

## Known Limitations

- Requires steady, even front-facing lighting; strong backlighting or very dim rooms degrade SNR.
- Head movement introduces motion artifacts; the system pauses BPM updates during excessive motion.
- Webcam frame rate and compression affect signal quality.
