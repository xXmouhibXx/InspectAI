"""Train a product model from the command line (same engine as the desktop app).

Examples
--------
    # MVTec AD category (uses <root>/<category>/train/good)
    python train.py --name screw --images datasets/mvtec_ad/screw/train/good

    # Your own product: a folder of photos of GOOD parts only
    python train.py --name bottle_cap --images D:/factory/caps_ok --quality balanced
"""

import argparse
from pathlib import Path

from inspectai.engine import InspectionModel, QUALITY_PRESETS, list_images, pick_device
from inspectai.storage import models_dir


def main():
    ap = argparse.ArgumentParser(description="Train an InspectAI product model on good images.")
    ap.add_argument("--name", required=True, help="Product name, e.g. 'screw'")
    ap.add_argument("--images", required=True, help="Folder containing images of GOOD products")
    ap.add_argument("--quality", choices=list(QUALITY_PRESETS), default="fast")
    ap.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    ap.add_argument("--out", default=None, help="Output .pt file (default: app models folder)")
    args = ap.parse_args()

    images = list_images(args.images)
    print(f"Found {len(images)} images in {args.images}")
    model = InspectionModel.train(
        args.name, images, quality=args.quality, device=pick_device(args.device),
        progress=lambda f, m: print(f"[{f * 100:5.1f}%] {m}"),
    )
    out = Path(args.out) if args.out else models_dir() / f"{args.name}.pt"
    model.save(out)
    i = model.info
    print(f"\nSaved model to {out}")
    print(f"  train images: {i.n_train_images}, calibration images: {i.n_val_images}")
    print(f"  memory bank: {i.memory_bank_size} patches, threshold: {i.threshold:.3f}")


if __name__ == "__main__":
    main()
