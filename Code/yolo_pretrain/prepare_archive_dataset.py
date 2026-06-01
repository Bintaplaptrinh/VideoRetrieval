import argparse
import random
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = ROOT / "Data" / "archive"
DEFAULT_OUT = ROOT / "Code" / "artifacts" / "archive_yolo"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert Data/archive images and YOLO txt labels into train/valid folders."
    )
    parser.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def rewrite_label(src: Path, dst: Path) -> None:
    rows = []
    if src.exists():
        for line in src.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 5:
                parts[0] = "0"
                rows.append(" ".join(parts[:5]))
    dst.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if not args.archive_dir.exists():
        raise FileNotFoundError(args.archive_dir)

    images = sorted(
        p for p in args.archive_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    random.Random(args.seed).shuffle(images)
    split_at = int(len(images) * (1 - args.val_ratio))
    splits = {"train": images[:split_at], "valid": images[split_at:]}

    for split, split_images in splits.items():
        image_dir = args.out_dir / split / "images"
        label_dir = args.out_dir / split / "labels"
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        for source_image in split_images:
            name = "_".join(source_image.relative_to(args.archive_dir).parts)
            target_image = image_dir / name
            target_label = label_dir / f"{Path(name).stem}.txt"
            shutil.copy2(source_image, target_image)
            rewrite_label(source_image.with_suffix(".txt"), target_label)

    data_yaml = args.out_dir / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {args.out_dir.as_posix()}",
                "train: train/images",
                "val: valid/images",
                "test: valid/images",
                "nc: 1",
                "names: ['vehicle']",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Prepared {len(images)} archive images at {args.out_dir}")
    print(f"YOLO data yaml: {data_yaml}")


if __name__ == "__main__":
    main()
