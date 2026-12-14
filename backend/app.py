"""FastAPI application entrypoint serving API routes and the web frontend."""

from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.config import HOST, PORT
from backend.routes import camera_manager, router

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(
    title="Webcam Heart Rate Monitor",
    description="Experimental rPPG webcam heart rate monitoring MVP.",
    version="1.0.0",
)

app.include_router(router)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "Frontend not found. Place index.html in frontend/."}


@app.on_event("shutdown")
def on_shutdown():
    camera_manager.stop()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app:app", host=HOST, port=PORT, reload=False)
