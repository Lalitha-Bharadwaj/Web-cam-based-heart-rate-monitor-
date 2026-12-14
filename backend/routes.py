"""FastAPI routes for Webcam Heart Rate Monitor."""

import time
from typing import Optional
from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse, StreamingResponse

from backend.camera import CameraManager

router = APIRouter(prefix="/api", tags=["heart-rate"])
camera_manager = CameraManager()


@router.get("/health")
def health_check():
    return {"status": "ok"}


@router.get("/status")
def get_status():
    return JSONResponse(content=camera_manager.get_status())


@router.post("/start")
def start_monitoring(camera_index: Optional[int] = Query(default=None, ge=0, le=10)):
    return JSONResponse(content=camera_manager.start(camera_index=camera_index))


@router.post("/stop")
def stop_monitoring():
    return JSONResponse(content=camera_manager.stop())


@router.post("/toggle")
def toggle_monitoring(camera_index: Optional[int] = Query(default=None, ge=0, le=10)):
    return JSONResponse(content=camera_manager.toggle(camera_index=camera_index))


@router.post("/restart")
def restart_monitoring(camera_index: Optional[int] = Query(default=None, ge=0, le=10)):
    return JSONResponse(content=camera_manager.restart(camera_index=camera_index))


@router.post("/reset")
def reset_measurement():
    return JSONResponse(content=camera_manager.reset_measurement())


@router.get("/cameras")
def list_cameras():
    return JSONResponse(content={"cameras": camera_manager.list_cameras()})


def _mjpeg_generator():
    last_seq = -1
    while True:
        status = camera_manager.get_status()
        if not status["running"] or status.get("display_state") in (
            "camera_off",
            "camera_error",
            "no_signal",
        ):
            break
        seq = camera_manager.get_frame_seq()
        if seq != last_seq:
            jpeg = camera_manager.get_latest_jpeg()
            if jpeg is not None:
                last_seq = seq
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                )
        time.sleep(0.033)


@router.get("/video_feed")
def video_feed():
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )
