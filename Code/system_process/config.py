from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT_DIR / "Code"
DATA_DIR = ROOT_DIR / "Data"

DEFAULT_CLIPS_DIR = DATA_DIR / "CCTV_VMR" / "data" / "event_clips"
DEFAULT_INDEX_DIR = CODE_DIR / "artifacts" / "index"
DEFAULT_CROP_DIR = CODE_DIR / "artifacts" / "crops"
DEFAULT_UPLOAD_DIR = CODE_DIR / "artifacts" / "uploads"
DEFAULT_ANNOTATION_DIR = CODE_DIR / "artifacts" / "annotations"
TRAINED_YOLO26S_WEIGHTS = (
    CODE_DIR
    / "artifacts"
    / "yolo_runs"
    / "vietnam_vehicle_detector2"
    / "weights"
    / "best.pt"
)
LEGACY_TRAINED_YOLO_WEIGHTS = (
    CODE_DIR
    / "artifacts"
    / "yolo_runs"
    / "vietnam_vehicle_detector"
    / "weights"
    / "best.pt"
)
LOCAL_YOLO26_WEIGHTS = CODE_DIR / "yolo26n.pt"
LOCAL_YOLO11_WEIGHTS = CODE_DIR / "yolo11n.pt"
for _candidate in (
    TRAINED_YOLO26S_WEIGHTS,
    LEGACY_TRAINED_YOLO_WEIGHTS,
    LOCAL_YOLO26_WEIGHTS,
    LOCAL_YOLO11_WEIGHTS,
):
    if _candidate.exists():
        DEFAULT_YOLO_WEIGHTS = _candidate
        break
else:
    DEFAULT_YOLO_WEIGHTS = LOCAL_YOLO11_WEIGHTS

CAPTION_MODEL = "google/tipsv2-b14"
CAPTION_MODEL_REVISION = "245de45054528d86029a06375bd7ba12a93f5b20"
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH = 50
TURBOQUANT_BITS = 2
TURBOQUANT_SEED = 42
VEHICLE_CLASS_NAMES = {
    "bicycle",
    "bike",
    "bus",
    "car",
    "licenseplate",
    "motor",
    "motorbike",
    "motorcycle",
    "motorcyclist",
    "nohelmet",
    "person",
    "truck",
    "vehicle",
}
