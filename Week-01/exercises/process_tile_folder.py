from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def resize_to_width(image, target_width: int):
    height, width = image.shape[:2]
    target_height = max(1, round(height * target_width / width))
    return cv2.resize(image, (target_width, target_height))


def process_image(
    image_path: Path,
    out_dir: Path,
    width: int = 320,
    low_thresh: int = 25,
    high_thresh: int = 75,
) -> bool:
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"[skip] Unreadable image: {image_path}")
        return False

    resized = resize_to_width(image, width)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, low_thresh, high_thresh)

    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    panels = [
        ("Original", rgb, None),
        ("Grayscale", gray, "gray"),
        (f"Canny ({low_thresh}/{high_thresh})", edges, "gray"),
    ]
    for ax, (title, img, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap, vmin=0 if cmap else None, vmax=255 if cmap else None)
        ax.set_title(title)
        ax.axis("off")

    fig.tight_layout()
    out_path = out_dir / f"{image_path.stem}_panels.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[ok] {image_path.name} -> {out_path.name}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Process a folder of tile images.")
    parser.add_argument("input_dir", type=Path, help="Folder containing tile images")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/week01"),
        help="Directory for saved panel images",
    )
    parser.add_argument("--width", type=int, default=320, help="Resize width in pixels")
    parser.add_argument("--low", type=int, default=25, help="Canny low threshold")
    parser.add_argument("--high", type=int, default=75, help="Canny high threshold")
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {args.input_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    candidates = sorted(
        p for p in args.input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    processed = 0
    for path in candidates:
        if process_image(path, args.out_dir, args.width, args.low, args.high):
            processed += 1

    print(f"Done. Processed {processed}/{len(candidates)} candidate image(s).")


if __name__ == "__main__":
    main()
