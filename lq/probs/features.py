"""Frozen ImageNet ResNet-50 features for small images (e.g. CIFAR-10).

The backbone is pretrained on ImageNet only and never sees CIFAR labels, so
extracting features once for all rows does not leak label information into the
cross-validated classifier that sits on top.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BACKBONE = "resnet50"
WEIGHTS = ResNet50_Weights.IMAGENET1K_V2


def feature_cache_path(
    base: str | Path, image_size: int, backbone: str = BACKBONE, weights: str = WEIGHTS.name
) -> Path:
    """Cache file for these extraction settings: ``base`` plus a suffix naming them.

    Different settings get different files, so stale features are never loaded.
    """
    base = Path(base)
    return base.with_name(f"{base.stem}__{backbone}-{weights}-{image_size}px{base.suffix}")


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


@torch.no_grad()
def extract_resnet50_features(
    images_uint8: np.ndarray,
    batch_size: int = 64,
    device: str = "auto",
    image_size: int = 224,
) -> np.ndarray:
    """Return penultimate-layer (2048-d) features, shape (n, 2048), float32.

    Args:
        images_uint8: (n, H, W, 3) uint8 RGB images, e.g. ``CIFAR10.data``.
        batch_size: images per forward pass (64 fits a 4 GB GPU in fp32).
        device: "auto", "cuda" or "cpu".
        image_size: images are bilinearly resized to this square size.
    """
    dev = resolve_device(device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    model = resnet50(weights=WEIGHTS)
    model.fc = torch.nn.Identity()
    model.eval().to(dev)

    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)

    out = np.empty((len(images_uint8), 2048), dtype=np.float32)
    for start in range(0, len(images_uint8), batch_size):
        batch = torch.from_numpy(images_uint8[start : start + batch_size]).to(dev)
        x = batch.permute(0, 3, 1, 2).float().div_(255.0)
        x = F.interpolate(x, size=(image_size, image_size), mode="bilinear", align_corners=False)
        x = (x - mean) / std
        out[start : start + len(batch)] = model(x).cpu().numpy()
    return out
