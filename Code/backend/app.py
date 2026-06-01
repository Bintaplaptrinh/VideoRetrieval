from __future__ import annotations

import mimetypes
import shutil
import sys
import uuid
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[2]
SYSTEM_DIR = ROOT / "Code" / "system_process"
if str(SYSTEM_DIR) not in sys.path:
    sys.path.insert(0, str(SYSTEM_DIR))

from build_index import retrieve_video_moments  # noqa: E402
from config import DEFAULT_ANNOTATION_DIR, DEFAULT_UPLOAD_DIR, DEFAULT_YOLO_WEIGHTS  # noqa: E402
from models import CaptionEmbedder, YoloVehicleDetector  # noqa: E402


app = FastAPI(title="Upload Video Moment Retrieval")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

detector: YoloVehicleDetector | None = None
embedder: CaptionEmbedder | None = None


def get_detector() -> YoloVehicleDetector:
    global detector
    if detector is None:
        detector = YoloVehicleDetector(str(DEFAULT_YOLO_WEIGHTS), confidence=0.25)
    return detector


def get_embedder() -> CaptionEmbedder:
    global embedder
    if embedder is None:
        embedder = CaptionEmbedder()
    return embedder


def media_url(path: Path | str) -> str:
    return f"/media?path={quote(str(path), safe='')}"


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "mode": "upload-demo",
        "upload_dir": str(DEFAULT_UPLOAD_DIR),
        "annotation_dir": str(DEFAULT_ANNOTATION_DIR),
        "yolo_weights": str(DEFAULT_YOLO_WEIGHTS),
        "search_engine": "hnswlib",
        "turboquant_available": True,
    }


@app.post("/api/retrieve")
def retrieve(
    query: str = Form(...),
    video: UploadFile = File(...),
    top_k: int = Form(10),
    sample_step: float = Form(1.0),
    max_frames: int = Form(30),
    turboquant: bool = Form(False),
):
    if not query.strip():
        raise HTTPException(400, "Query is required")
    if top_k < 1 or top_k > 50:
        raise HTTPException(400, "top_k must be between 1 and 50")
    if sample_step <= 0:
        raise HTTPException(400, "sample_step must be positive")
    if max_frames < 1 or max_frames > 300:
        raise HTTPException(400, "max_frames must be between 1 and 300")

    DEFAULT_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(video.filename or "upload.mp4").suffix or ".mp4"
    upload_path = DEFAULT_UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    with upload_path.open("wb") as f:
        shutil.copyfileobj(video.file, f)

    try:
        output = retrieve_video_moments(
            video_path=upload_path,
            query=query.strip(),
            detector=get_detector(),
            embedder=get_embedder(),
            annotation_dir=DEFAULT_ANNOTATION_DIR,
            sample_step=sample_step,
            max_frames=max_frames,
            top_k=top_k,
            use_turboquant=turboquant,
        )
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc

    output["video_url"] = media_url(upload_path)
    for item in output["results"]:
        item["image_url"] = media_url(item["image_path"])
        item["video_at_second_url"] = f"{media_url(upload_path)}#t={item['second']}"
    return output


@app.get("/media")
def media(path: str):
    requested = Path(path)
    if not requested.exists():
        raise HTTPException(404, "File not found")
    media_type = mimetypes.guess_type(str(requested))[0] or "application/octet-stream"
    return FileResponse(str(requested), media_type=media_type)
