"""Anomaly detection engine (PatchCore).

How it works
------------
1. Training uses ONLY images of good products.
   Each image goes through a pretrained CNN (Wide-ResNet-50). Mid-level
   features (layer2 + layer3) describe every small patch of the image.
2. All "normal" patch features are collected, and a representative subset
   (greedy coreset) is kept as the *memory bank*.
3. A few good images are held out to calibrate the decision threshold
   automatically (mean + 3 * std of their anomaly scores).
4. At inspection time every patch of the new image is compared with its
   nearest neighbour in the memory bank. Large distance = abnormal.
   The distances form the heatmap; the largest one is the anomaly score.

Reference: Roth et al., "Towards Total Recall in Industrial Anomaly
Detection" (CVPR 2022).
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Quality presets: fraction of patch features kept in the memory bank.
QUALITY_PRESETS = {"fast": 0.01, "balanced": 0.05, "accurate": 0.10}

ProgressFn = Callable[[float, str], None]


def list_images(folder: str | Path, recursive: bool = True) -> list[Path]:
    folder = Path(folder)
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in folder.glob(pattern) if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file())


def pick_device(preference: str = "auto") -> torch.device:
    if preference == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available() and preference in ("auto", "gpu"):
        return torch.device("cuda")
    return torch.device("cpu")


# --------------------------------------------------------------------------- #
# Feature extraction
# --------------------------------------------------------------------------- #
class FeatureExtractor(nn.Module):
    """Wide-ResNet-50 layer2 + layer3 features with local neighbourhood pooling."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import wide_resnet50_2, Wide_ResNet50_2_Weights

        if os.environ.get("INSPECTAI_NO_PRETRAINED") == "1":  # offline testing only
            pretrained = False
        if not pretrained:
            torch.manual_seed(0)  # identical random weights across processes
        weights = Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
        net = wide_resnet50_2(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        f2 = F.avg_pool2d(f2, kernel_size=3, stride=1, padding=1)
        f3 = F.avg_pool2d(f3, kernel_size=3, stride=1, padding=1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], dim=1)  # (B, 1536, H/8, W/8)


_EXTRACTOR_CACHE: dict[str, FeatureExtractor] = {}


def get_extractor(device: torch.device) -> FeatureExtractor:
    key = str(device)
    if key not in _EXTRACTOR_CACHE:
        _EXTRACTOR_CACHE[key] = FeatureExtractor().to(device)
    return _EXTRACTOR_CACHE[key]


# --------------------------------------------------------------------------- #
# Pre-processing
# --------------------------------------------------------------------------- #
def load_rgb(source: str | Path | np.ndarray | Image.Image) -> Image.Image:
    """Accepts a path, a PIL image, or an OpenCV BGR array."""
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            return Image.fromarray(arr).convert("RGB")
        return Image.fromarray(arr[..., ::-1].copy())  # BGR -> RGB
    return Image.open(source).convert("RGB")


def preprocess(img: Image.Image, image_size: int, crop_size: int) -> tuple[torch.Tensor, np.ndarray]:
    """Resize + centre crop. Returns the normalised tensor and the cropped RGB image."""
    img = img.resize((image_size, image_size), Image.BILINEAR)
    off = (image_size - crop_size) // 2
    img = img.crop((off, off, off + crop_size, off + crop_size))
    rgb = np.asarray(img, dtype=np.uint8)
    t = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (t - mean) / std, rgb


def _gaussian_blur(x: torch.Tensor, sigma: float = 4.0) -> torch.Tensor:
    radius = int(math.ceil(3 * sigma))
    k = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-(k**2) / (2 * sigma**2))
    k = k / k.sum()
    x = F.pad(x, (radius, radius, radius, radius), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1))
    x = F.conv2d(x, k.view(1, 1, -1, 1))
    return x


# --------------------------------------------------------------------------- #
# Coreset
# --------------------------------------------------------------------------- #
def greedy_coreset(projected: torch.Tensor, n_select: int, progress: ProgressFn | None = None) -> torch.Tensor:
    """Iterative farthest-point sampling on randomly projected features."""
    n_total = projected.shape[0]
    if n_select >= n_total:
        return torch.arange(n_total)
    min_dist = torch.full((n_total,), float("inf"), device=projected.device)
    idx = random.randrange(n_total)
    selected = torch.empty(n_select, dtype=torch.long)
    report_every = max(1, n_select // 50)
    for i in range(n_select):
        selected[i] = idx
        d = ((projected - projected[idx]) ** 2).sum(dim=1)
        min_dist = torch.minimum(min_dist, d)
        idx = int(torch.argmax(min_dist))
        if progress and i % report_every == 0:
            progress(i / n_select, f"Selecting representative patches {i}/{n_select}")
    return selected


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
@dataclass
class ModelInfo:
    name: str
    created: str = ""
    n_train_images: int = 0
    n_val_images: int = 0
    image_size: int = 256
    crop_size: int = 224
    coreset_ratio: float = 0.01
    memory_bank_size: int = 0
    threshold: float = 0.0          # raw-distance decision threshold
    val_mean: float = 0.0
    val_std: float = 0.0
    val_max: float = 0.0
    train_seconds: float = 0.0
    backbone: str = "wide_resnet50_2 (layer2+layer3)"
    extra: dict = field(default_factory=dict)


@dataclass
class InspectionResult:
    is_defect: bool
    score: float               # normalised: 0.5 == threshold, clipped to [0, 1]
    raw_score: float
    threshold: float           # effective raw threshold used (after sensitivity)
    anomaly_map: np.ndarray    # (H, W) raw distances, same size as `image`
    image: np.ndarray          # cropped RGB image actually analysed
    inference_ms: float

    @property
    def label(self) -> str:
        return "FAIL" if self.is_defect else "PASS"


class InspectionModel:
    def __init__(self, memory_bank: torch.Tensor, info: ModelInfo, device: torch.device | None = None):
        self.device = device or pick_device()
        self.memory_bank = memory_bank.to(self.device, dtype=torch.float32)
        self.info = info
        self.extractor = get_extractor(self.device)

    # ---------------------------- training ---------------------------- #
    @classmethod
    def train(
        cls,
        name: str,
        images: Iterable[str | Path],
        quality: str = "fast",
        val_fraction: float = 0.15,
        image_size: int = 256,
        crop_size: int = 224,
        batch_size: int = 8,
        max_images: int = 500,
        device: torch.device | None = None,
        progress: ProgressFn | None = None,
        seed: int = 0,
    ) -> "InspectionModel":
        t0 = time.time()
        device = device or pick_device()
        prog = progress or (lambda f, m: None)
        random.seed(seed)
        torch.manual_seed(seed)

        paths = [Path(p) for p in images]
        if len(paths) < 10:
            raise ValueError(f"At least 10 good images are needed to train (found {len(paths)}).")
        random.shuffle(paths)
        paths = paths[:max_images]
        n_val = max(3, int(round(len(paths) * val_fraction)))
        val_paths, train_paths = paths[:n_val], paths[n_val:]

        prog(0.0, "Loading feature extractor (first run downloads ~130 MB of weights)")
        extractor = get_extractor(device)

        # 1) Collect patch features of good images
        feats_list, proj_list = [], []
        projection = None
        for start in range(0, len(train_paths), batch_size):
            batch_paths = train_paths[start:start + batch_size]
            x = torch.stack([preprocess(load_rgb(p), image_size, crop_size)[0] for p in batch_paths]).to(device)
            f = extractor(x)                               # B, C, h, w
            f = f.permute(0, 2, 3, 1).reshape(-1, f.shape[1])
            if projection is None:
                g = torch.Generator(device="cpu").manual_seed(seed)
                projection = (torch.randn(f.shape[1], 128, generator=g) / math.sqrt(128)).to(device)
            proj_list.append((f @ projection).cpu())
            feats_list.append(f.half().cpu())              # half precision keeps RAM low
            done = min(start + batch_size, len(train_paths))
            prog(0.6 * done / len(train_paths), f"Extracting features {done}/{len(train_paths)} images")

        features = torch.cat(feats_list)
        projected = torch.cat(proj_list).to(device)
        del feats_list, proj_list

        # 2) Coreset subsampling -> memory bank
        ratio = QUALITY_PRESETS.get(quality, quality if isinstance(quality, float) else 0.01)
        n_select = max(1, int(features.shape[0] * ratio))
        idx = greedy_coreset(projected, n_select, lambda f, m: prog(0.6 + 0.3 * f, m))
        memory_bank = features[idx].float()
        del features, projected

        info = ModelInfo(
            name=name,
            created=time.strftime("%Y-%m-%d %H:%M"),
            n_train_images=len(train_paths),
            n_val_images=len(val_paths),
            image_size=image_size,
            crop_size=crop_size,
            coreset_ratio=float(ratio),
            memory_bank_size=int(memory_bank.shape[0]),
        )
        model = cls(memory_bank, info, device)

        # 3) Calibrate threshold on held-out good images
        prog(0.92, "Calibrating decision threshold")
        scores = np.array([model._raw_score_only(load_rgb(p)) for p in val_paths])
        info.val_mean, info.val_std, info.val_max = float(scores.mean()), float(scores.std()), float(scores.max())
        info.threshold = max(info.val_mean + 3.0 * info.val_std, info.val_max * 1.02)
        info.train_seconds = round(time.time() - t0, 1)
        prog(1.0, f"Done in {info.train_seconds:.0f}s - memory bank {info.memory_bank_size} patches")
        return model

    # ---------------------------- inference --------------------------- #
    @torch.no_grad()
    def _patch_scores(self, img: Image.Image) -> tuple[torch.Tensor, np.ndarray, tuple[int, int]]:
        x, rgb = preprocess(img, self.info.image_size, self.info.crop_size)
        f = self.extractor(x.unsqueeze(0).to(self.device))
        h, w = f.shape[-2:]
        f = f[0].permute(1, 2, 0).reshape(-1, f.shape[1])
        best = torch.full((f.shape[0],), float("inf"), device=self.device)
        for chunk in torch.split(self.memory_bank, 8192):
            best = torch.minimum(best, torch.cdist(f, chunk).min(dim=1).values)
        return best, rgb, (h, w)

    def _raw_score_only(self, img: Image.Image) -> float:
        best, _, _ = self._patch_scores(img)
        return float(best.max())

    def predict(self, source, sensitivity: float = 1.0) -> InspectionResult:
        """sensitivity > 1 = stricter (flags more), < 1 = more tolerant."""
        t0 = time.perf_counter()
        best, rgb, (h, w) = self._patch_scores(load_rgb(source))
        raw = float(best.max())
        amap = best.view(1, 1, h, w)
        amap = F.interpolate(amap, size=rgb.shape[:2], mode="bilinear", align_corners=False)
        amap = _gaussian_blur(amap, sigma=4.0)[0, 0].cpu().numpy()
        thr = self.info.threshold / max(sensitivity, 1e-3)
        score = float(np.clip(0.5 * raw / thr, 0.0, 1.0))
        return InspectionResult(
            is_defect=raw > thr,
            score=score,
            raw_score=raw,
            threshold=thr,
            anomaly_map=amap,
            image=rgb,
            inference_ms=(time.perf_counter() - t0) * 1000,
        )

    # ---------------------------- persistence ------------------------- #
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"memory_bank": self.memory_bank.half().cpu(), "info": asdict(self.info)}, path)
        path.with_suffix(".json").write_text(json.dumps(asdict(self.info), indent=2))

    @classmethod
    def load(cls, path: str | Path, device: torch.device | None = None) -> "InspectionModel":
        data = torch.load(path, map_location="cpu", weights_only=False)
        return cls(data["memory_bank"].float(), ModelInfo(**data["info"]), device)


# --------------------------------------------------------------------------- #
# Visualisation helpers
# --------------------------------------------------------------------------- #
def _jet(v: np.ndarray) -> np.ndarray:
    """v in [0,1] -> RGB uint8 'jet'-like colormap without matplotlib."""
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def heatmap_overlay(result: InspectionResult) -> np.ndarray:
    """RGB image with the anomaly heatmap blended on top.

    Colour scale is tied to the decision threshold, so the same colour always
    means the same thing: blue = normal, yellow = at threshold, red = clearly defective.
    """
    v = np.clip(result.anomaly_map / (2.0 * result.threshold), 0.0, 1.0)
    color = _jet(v).astype(np.float32)
    alpha = (np.clip((v - 0.2) / 0.3, 0.0, 1.0) * 0.55 + 0.15)[..., None]
    out = result.image.astype(np.float32) * (1 - alpha) + color * alpha
    if result.is_defect:  # outline defect regions
        mask = result.anomaly_map > result.threshold
        edge = mask ^ np.roll(mask, 1, 0) | mask ^ np.roll(mask, 1, 1)
        out[edge] = (255, 40, 40)
    return out.clip(0, 255).astype(np.uint8)
