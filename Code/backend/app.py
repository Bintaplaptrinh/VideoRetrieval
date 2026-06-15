from __future__ import annotations

import mimetypes
import sys
import threading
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

from build_index import VIDEO_EXTS, retrieve_video_moments  # noqa: E402
from config import DEFAULT_ANNOTATION_DIR, DEFAULT_UPLOAD_DIR, DEFAULT_YOLO_WEIGHTS  # noqa: E402
from models import EmbeddingEncoder, VietnameseToEnglishTranslator, YoloVehicleDetector  # noqa: E402


# Reject uploads larger than this to avoid filling the disk (1.5 GB).
MAX_UPLOAD_BYTES = 1_500 * 1024 * 1024
# Directories from which /media is allowed to serve files.
MEDIA_ROOTS = (DEFAULT_UPLOAD_DIR.resolve(), DEFAULT_ANNOTATION_DIR.resolve())

app = FastAPI(title="Upload Video Moment Retrieval")
# allow_origins=["*"] is incompatible with allow_credentials=True (browsers
# reject it); this demo needs no cookies/credentials, so keep credentials off.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

detector: YoloVehicleDetector | None = None
embedder: EmbeddingEncoder | None = None
translator: VietnameseToEnglishTranslator | None = None
_model_lock = threading.Lock()


def get_detector() -> YoloVehicleDetector:
    global detector
    if detector is None:
        with _model_lock:
            if detector is None:
                detector = YoloVehicleDetector(str(DEFAULT_YOLO_WEIGHTS), confidence=0.25)
    return detector


def get_embedder() -> EmbeddingEncoder:
    global embedder
    if embedder is None:
        with _model_lock:
            if embedder is None:
                embedder = EmbeddingEncoder()
    return embedder


def get_translator() -> VietnameseToEnglishTranslator:
    global translator
    if translator is None:
        with _model_lock:
            if translator is None:
                translator = VietnameseToEnglishTranslator()
    return translator


def media_url(path: Path | str) -> str:
    return f"/media?path={quote(str(path), safe='')}"


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "mode": "upload-demo",
        "retrieval": "embedding-only",
        "upload_dir": str(DEFAULT_UPLOAD_DIR),
        "annotation_dir": str(DEFAULT_ANNOTATION_DIR),
        "yolo_weights": str(DEFAULT_YOLO_WEIGHTS),
        "search_engine": "exact (HNSW/TurboQuant optional)",
        "reranker": "exact full-precision cosine",
        "turboquant_available": True,
        "languages": ["en", "vi"],
        "vi_to_en_model": "vinai/vinai-translate-vi2en-v2",
    }


@app.post("/api/retrieve")
def retrieve(
    query: str = Form(...),
    video: UploadFile = File(...),
    top_k: int = Form(10),
    query_language: str = Form("en"),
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
    language = query_language.lower().strip()
    if language not in {"en", "vi"}:
        raise HTTPException(400, "query_language must be either 'en' or 'vi'")

    DEFAULT_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(video.filename or "upload.mp4").suffix.lower() or ".mp4"
    if suffix not in VIDEO_EXTS:
        raise HTTPException(
            400, f"Unsupported video type '{suffix}'. Allowed: {sorted(VIDEO_EXTS)}"
        )
    upload_path = DEFAULT_UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    written = 0
    try:
        with upload_path.open("wb") as f:
            while chunk := video.file.read(1024 * 1024):
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "Uploaded video exceeds the size limit")
                f.write(chunk)
    except HTTPException:
        upload_path.unlink(missing_ok=True)
        raise

    try:
        output = retrieve_video_moments(
            video_path=upload_path,
            query=query.strip(),
            detector=get_detector(),
            embedder=get_embedder(),
            translator=get_translator() if language == "vi" else None,
            query_language=language,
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
    # Resolve and confine to the allowed media roots to prevent path traversal
    # / arbitrary file reads (e.g. ?path=/etc/passwd).
    try:
        requested = Path(path).resolve()
    except (OSError, RuntimeError):
        raise HTTPException(400, "Invalid path")
    if not any(requested == root or root in requested.parents for root in MEDIA_ROOTS):
        raise HTTPException(403, "Access denied")
    if not requested.is_file():
        raise HTTPException(404, "File not found")
    media_type = mimetypes.guess_type(str(requested))[0] or "application/octet-stream"
    return FileResponse(str(requested), media_type=media_type)
