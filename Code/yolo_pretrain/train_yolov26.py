import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_DATA = ROOT / "Code" / "artifacts" / "archive_yolo" / "data.yaml"
MERGED_DATA = ROOT / "Dataset" / "_merged_all" / "data.yaml"
DEFAULT_DATA = ARCHIVE_DATA if ARCHIVE_DATA.exists() else MERGED_DATA
DEFAULT_OUT = ROOT / "Code" / "artifacts" / "yolo_runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train/fine-tune the detector used by the retrieval pipeline."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--model",
        default="yolo26s.pt",
        help=(
            "Ultralytics model/checkpoint to start from. Put a local checkpoint path "
            "here if the machine has no internet."
        ),
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None, help="Example: 0, cpu, cuda")
    parser.add_argument("--project", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--name", default="vietnam_vehicle_detector")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.exists():
        raise FileNotFoundError(f"Dataset yaml not found: {args.data}")

    args.project.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.model))
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(args.project),
        name=args.name,
    )

    print("Training finished.")
    print(f"Best weights are usually under: {args.project / args.name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
