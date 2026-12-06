"""CIFAR-10N: CIFAR-10 training images with real human noisy labels.

Labels: ``CIFAR-10_human.pt`` from https://github.com/UCSC-REAL/cifar-10-100n
(Wei et al., ICLR 2022; CC BY-NC 4.0, so downloaded, never committed). It is a
dict of six int64 arrays of shape (50000,): ``clean_label``, ``aggre_label``,
``worse_label``, ``random_label1``, ``random_label2``, ``random_label3``. They
follow the Python-version (pickle batch) CIFAR-10 training order that
torchvision uses. ``load_cifar10n`` asserts this by checking that
``clean_label`` equals torchvision's targets for all 50000 images.
"""

from __future__ import annotations

import codecs
import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LABELS_URL = (
    "https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/CIFAR-10_human.pt"
)
LABELS_SHA256 = "873e69c39cb9b5e97fb6bae2d60bb59b38a5cbc31d2b868f7903dcb2b9dd2310"
LABEL_SETS = (
    "clean_label",
    "aggre_label",
    "worse_label",
    "random_label1",
    "random_label2",
    "random_label3",
)
N_TRAIN, N_CLASSES = 50_000, 10


@dataclass(frozen=True)
class CIFAR10N:
    images: np.ndarray  # (50000, 32, 32, 3) uint8 RGB, torchvision order
    noisy_labels: np.ndarray  # (50000,) int64, the selected label set
    clean_labels: np.ndarray  # (50000,) int64, original CIFAR-10 labels
    label_set: str
    classes: tuple[str, ...]


def download_labels(root: str | Path) -> Path:
    """Fetch ``CIFAR-10_human.pt`` into ``root/cifar10n/`` and verify its hash."""
    path = Path(root) / "cifar10n" / "CIFAR-10_human.pt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {LABELS_URL}")
        urllib.request.urlretrieve(LABELS_URL, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != LABELS_SHA256:
        raise ValueError(f"{path} sha256 {digest} != expected {LABELS_SHA256}")
    return path


def load_label_file(path: str | Path) -> dict[str, np.ndarray]:
    """Load the label dict without executing arbitrary pickled code.

    The file is a pickled dict of numpy arrays, so ``weights_only=True`` needs
    exactly these numpy globals allowlisted (the file was written with
    numpy < 2, hence the legacy ``numpy.core`` name).
    """
    import torch
    from numpy._core.multiarray import _reconstruct

    allow = [
        (_reconstruct, "numpy.core.multiarray._reconstruct"),
        np.ndarray,
        np.dtype,
        np.dtypes.Int64DType,
        codecs.encode,
    ]
    with torch.serialization.safe_globals(allow):
        raw = torch.load(path, weights_only=True)
    return {k: np.asarray(v, dtype=np.int64) for k, v in raw.items()}


def load_cifar10n(root: str | Path = "data", label_set: str = "aggre_label") -> CIFAR10N:
    """Load CIFAR-10 train images (torchvision) with a CIFAR-10N label set."""
    from torchvision.datasets import CIFAR10

    if label_set not in LABEL_SETS:
        raise ValueError(f"label_set must be one of {LABEL_SETS}, got {label_set!r}")

    labels = load_label_file(download_labels(root))
    if set(labels) != set(LABEL_SETS):
        raise ValueError(f"unexpected keys in label file: {sorted(labels)}")
    for key, arr in labels.items():
        if arr.shape != (N_TRAIN,) or arr.min() < 0 or arr.max() >= N_CLASSES:
            raise ValueError(f"{key}: shape {arr.shape}, range [{arr.min()}, {arr.max()}]")

    ds = CIFAR10(root=str(Path(root) / "cifar10"), train=True, download=True)
    targets = np.asarray(ds.targets, dtype=np.int64)
    # Order check: CIFAR-10N's clean labels are the original CIFAR-10 labels, so
    # they must match torchvision's targets row for row.
    mismatches = int((labels["clean_label"] != targets).sum())
    if mismatches:
        raise ValueError(
            f"clean_label disagrees with torchvision targets on {mismatches} rows: "
            "label file is not in torchvision (python-version) order"
        )

    return CIFAR10N(
        images=ds.data,
        noisy_labels=labels[label_set],
        clean_labels=targets,
        label_set=label_set,
        classes=tuple(ds.classes),
    )
