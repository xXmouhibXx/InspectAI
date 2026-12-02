"""Generates a small MVTec-style dataset of synthetic metal washers.

Used to test the pipeline offline. For real results use MVTec AD (see README).

    python tests/make_synthetic_dataset.py --out datasets/synthetic
"""

import argparse
from pathlib import Path

import cv2
import numpy as np


def washer(rng: np.random.Generator, size: int = 256) -> np.ndarray:
    base = rng.normal(0, 1, (size, size)).astype(np.float32)
    base = cv2.GaussianBlur(base, (0, 0), sigmaX=6, sigmaY=0.6)  # brushed metal
    img = 110 + 18 * base / (base.std() + 1e-6)
    img += rng.uniform(-10, 10)  # lighting variation
    cx, cy = size // 2 + rng.integers(-4, 5), size // 2 + rng.integers(-4, 5)
    yy, xx = np.mgrid[:size, :size]
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ring = (r < 90) & (r > 38)
    img[ring] = img[ring] * 0.55 + 120
    img[r <= 38] = 40 + rng.normal(0, 3, (r <= 38).sum())
    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), (cx, cy)


def add_scratch(img, center, rng):
    cx, cy = center
    a = rng.uniform(0, 2 * np.pi)
    p1 = (int(cx + 50 * np.cos(a)), int(cy + 50 * np.sin(a)))
    p2 = (int(p1[0] + 35 * np.cos(a + 1.3)), int(p1[1] + 35 * np.sin(a + 1.3)))
    cv2.line(img, p1, p2, (235, 235, 235), 2, cv2.LINE_AA)
    return img


def add_spot(img, center, rng):
    cx, cy = center
    a = rng.uniform(0, 2 * np.pi)
    p = (int(cx + 65 * np.cos(a)), int(cy + 65 * np.sin(a)))
    cv2.circle(img, p, int(rng.integers(6, 10)), (25, 30, 45), -1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="datasets/synthetic")
    ap.add_argument("--n-train", type=int, default=60)
    ap.add_argument("--n-test", type=int, default=15)
    args = ap.parse_args()
    rng = np.random.default_rng(42)
    root = Path(args.out) / "metal_washer"
    jobs = [("train/good", args.n_train, None), ("test/good", args.n_test, None),
            ("test/scratch", args.n_test, add_scratch), ("test/spot", args.n_test, add_spot)]
    for sub, n, fn in jobs:
        d = root / sub
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img, c = washer(rng)
            if fn:
                img = fn(img, c, rng)
            cv2.imwrite(str(d / f"{i:03d}.png"), img)
    print(f"Synthetic dataset written to {root}")


if __name__ == "__main__":
    main()
