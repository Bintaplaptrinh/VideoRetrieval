from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np

from config import DEFAULT_ANNOTATION_DIR, DEFAULT_CLIPS_DIR, DEFAULT_INDEX_DIR, DEFAULT_YOLO_WEIGHTS
from models import Detection, EmbeddingEncoder, VietnameseToEnglishTranslator, YoloVehicleDetector
from vector_search import HnswMomentSearch, HnswSettings


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Demo retrieval for one video. This replaces the old offline index flow: "
            "process a video, search detected moments, and write JSON results."
        )
    )
    parser.add_argument("--video", type=Path, help="Single uploaded/local video to search.")
    parser.add_argument("--query", default="vehicle", help="Text prompt to retrieve.")
    parser.add_argument(
        "--query-language",
        choices=("en", "vi"),
        default="en",
        help="Language of the query. Vietnamese queries are translated to English before search.",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_INDEX_DIR / "last_upload_results.json")
    parser.add_argument("--annotation-dir", type=Path, default=DEFAULT_ANNOTATION_DIR)
    parser.add_argument("--yolo-weights", type=Path, default=DEFAULT_YOLO_WEIGHTS)
    parser.add_argument("--sample-step", type=float, default=1.0, help="Seconds between samples.")
    parser.add_argument("--max-frames", type=int, default=30, help="Max sampled frames per video.")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--turboquant",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable TurboQuant V3 2-bit Lloyd-Max compression as the search first stage.",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def iter_video_files(root: Path):
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in VIDEO_EXTS:
            yield path


def parse_datetime(path: Path) -> str:
    text = str(path)
    date_match = re.search(r"Ngay(\d{2})-(\d{2})-(\d{4})", text)
    hour_match = re.search(r"[\\/](\d{1,2})[\\/][^\\/]+$", text)
    if not date_match:
        return ""
    day, month, year = date_match.groups()
    hour = hour_match.group(1).zfill(2) if hour_match else "00"
    return f"{year}-{month}-{day} {hour}:00"


def sample_frames(video_path: Path, sample_step: float, max_frames: int):
    """Uniformly sample up to ``max_frames`` frames across the whole video.

    Reading is sequential (``grab``/``retrieve``), which is reliable across
    codecs -- unlike per-frame ``CAP_PROP_POS_FRAMES`` seeking. When the clip is
    longer than ``max_frames * sample_step`` allows, the stride is widened so the
    samples still span the entire duration instead of only the opening seconds.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    base_step = max(1, int(round(fps * sample_step)))
    stride = max(base_step, math.ceil(total / max_frames)) if total > 0 else base_step

    emitted = 0
    index = 0
    try:
        while emitted < max_frames:
            if not cap.grab():
                break
            if index % stride == 0:
                ok, frame = cap.retrieve()
                if ok:
                    yield index / fps, frame
                    emitted += 1
            index += 1
    finally:
        cap.release()


def draw_annotation(frame, detection: Detection, subtitle: str = ""):
    annotated = frame.copy()
    x1, y1, x2, y2 = detection.xyxy
    label = f"{detection.class_name} {detection.confidence:.2f}"
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (23, 107, 93), 3)
    cv2.rectangle(annotated, (x1, max(0, y1 - 30)), (min(x2, x1 + 360), y1), (23, 107, 93), -1)
    cv2.putText(
        annotated,
        label,
        (x1 + 6, max(18, y1 - 9)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if subtitle:
        cv2.putText(
            annotated,
            subtitle[:64],
            (12, annotated.shape[0] - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return annotated


def save_annotation(annotation_dir: Path, video_path: Path, second: float, index: int, image) -> str:
    annotation_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", video_path.stem)
    out = annotation_dir / f"{safe_stem}_{second:.2f}_{index}.jpg"
    cv2.imwrite(str(out), image)
    return str(out)


def detection_payload(detection: Detection, index: int) -> dict:
    return {
        "detection_index": index,
        "label": detection.class_name,
        "confidence": round(float(detection.confidence), 4),
        "box": [int(v) for v in detection.xyxy],
    }


def normalize_query(
    query: str,
    query_language: str = "en",
    translator: VietnameseToEnglishTranslator | None = None,
) -> tuple[str, dict]:
    language = query_language.lower().strip()
    if language not in {"en", "vi"}:
        raise ValueError("query_language must be either 'en' or 'vi'")

    original = query.strip()
    if language == "vi":
        if translator is None:
            raise ValueError("Vietnamese query retrieval requires a translator")
        translated = translator.translate(original).strip()
        search_query = translated or original
    else:
        translated = ""
        search_query = original

    return search_query, {
        "language": language,
        "original": original,
        "translated": translated,
        "search_text": search_query,
    }


def retrieve_video_moments(
    video_path: Path,
    query: str,
    detector: YoloVehicleDetector,
    embedder: EmbeddingEncoder,
    translator: VietnameseToEnglishTranslator | None = None,
    query_language: str = "en",
    annotation_dir: Path = DEFAULT_ANNOTATION_DIR,
    sample_step: float = 1.0,
    max_frames: int = 30,
    top_k: int = 10,
    use_turboquant: bool = False,
) -> dict:
    search_query, query_metadata = normalize_query(query, query_language, translator)
    moments = []
    vectors = []
    analyzed_frames = []
    pending = []  # (frame, detection) per moment, used to annotate only the top-k
    searcher = HnswMomentSearch(HnswSettings(use_turboquant=use_turboquant))

    for frame_second, frame in sample_frames(video_path, sample_step, max_frames):
        detections = detector.detect(frame)
        frame_detections = []
        for det_index, detection in enumerate(detections):
            x1, y1, x2, y2 = detection.xyxy
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            detection_data = detection_payload(detection, det_index)
            frame_detections.append(detection_data)
            vectors.append(embedder.encode_image(crop))
            moments.append(
                {
                    "second": round(float(frame_second), 2),
                    **detection_data,
                    "text": detection.class_name,
                }
            )
            pending.append((frame, detection))
        if frame_detections:
            analyzed_frames.append(
                {"second": round(float(frame_second), 2), "detections": frame_detections}
            )

    if not moments:
        return {
            "query": query,
            "query_language": query_metadata["language"],
            "translated_query": query_metadata["translated"],
            "search_query": query_metadata["search_text"],
            "video_path": str(video_path),
            "datetime": parse_datetime(video_path),
            "sample_step": sample_step,
            "processed_moments": 0,
            "analyzed_frames": analyzed_frames,
            "search": searcher.metadata(0),
            "results": [],
        }

    query_vector = embedder.encode_text(search_query)
    matrix = np.vstack(vectors).astype("float32")
    search_output = searcher.search(matrix, query_vector, top_k)
    results = []
    for rank, match in enumerate(search_output.matches, start=1):
        item = dict(moments[match.index])
        # Annotate only the ranked results (not every detection) to avoid
        # unbounded disk I/O in artifacts/annotations/.
        frame, detection = pending[match.index]
        annotated = draw_annotation(frame, detection, item["text"])
        item["image_path"] = save_annotation(
            annotation_dir, video_path, item["second"], item["detection_index"], annotated
        )
        item["rank"] = rank
        item["score"] = round(float(match.score), 4)
        results.append(item)

    return {
        "query": query,
        "query_language": query_metadata["language"],
        "translated_query": query_metadata["translated"],
        "search_query": query_metadata["search_text"],
        "video_path": str(video_path),
        "datetime": parse_datetime(video_path),
        "sample_step": sample_step,
        "processed_moments": len(moments),
        "analyzed_frames": analyzed_frames,
        "search": search_output.metadata,
        "results": results,
    }


def main() -> None:
    args = parse_args()
    video_path = args.video
    if video_path is None:
        videos = list(iter_video_files(DEFAULT_CLIPS_DIR))
        if not videos:
            raise FileNotFoundError(f"No videos found under {DEFAULT_CLIPS_DIR}")
        video_path = videos[0]

    detector = YoloVehicleDetector(str(args.yolo_weights), confidence=args.conf)
    embedder = EmbeddingEncoder(device=args.device)
    translator = (
        VietnameseToEnglishTranslator(device=args.device) if args.query_language == "vi" else None
    )
    output = retrieve_video_moments(
        video_path=video_path,
        query=args.query,
        detector=detector,
        embedder=embedder,
        translator=translator,
        query_language=args.query_language,
        annotation_dir=args.annotation_dir,
        sample_step=args.sample_step,
        max_frames=args.max_frames,
        top_k=args.top_k,
        use_turboquant=args.turboquant,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote retrieval results to {args.out}")


if __name__ == "__main__":
    main()
