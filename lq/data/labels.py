"""Where a run's labels come from: one interface for human and synthetic noise.

``labels`` is what models train on. ``true_labels`` is for evaluation only and
must never be passed to cross-validation (``tests/test_true_labels_isolation.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lq.data.cifar10n import CIFAR10N
from lq.noise import inject_noise, make_noise_matrix


@dataclass(frozen=True, eq=False)
class LabelSource:
    labels: np.ndarray  # (n,) integers in [0, n_classes): what the models train on
    true_labels: np.ndarray | None  # (n,) evaluation only; None if there is no ground truth
    n_classes: int
    description: str  # recorded in config.json

    def __post_init__(self) -> None:
        _check_labels("labels", self.labels, self.n_classes)
        if self.true_labels is not None:
            _check_labels("true_labels", self.true_labels, self.n_classes)
            if self.true_labels.shape != self.labels.shape:
                raise ValueError(
                    f"true_labels {self.true_labels.shape} and labels {self.labels.shape} differ"
                )

    @property
    def error_mask(self) -> np.ndarray | None:
        """(n,) bool, True where the label is wrong; None without ground truth."""
        return None if self.true_labels is None else self.labels != self.true_labels

    @property
    def noise_matrix(self) -> np.ndarray | None:
        """Realized (k, k) noise: ``[i, j]`` = fraction of true class j labeled i.

        Column j is nan if no example truly belongs to class j; None without
        ground truth.
        """
        if self.true_labels is None:
            return None
        counts = np.zeros((self.n_classes, self.n_classes))
        np.add.at(counts, (self.labels, self.true_labels), 1)
        sizes = counts.sum(axis=0)
        return counts / np.where(sizes > 0, sizes, np.nan)


def cifar10n_label_source(ds: CIFAR10N, inject: dict | None = None) -> LabelSource:
    """The labels to train on for ``ds``.

    Without ``inject``: the CIFAR-10N label set ``ds`` was loaded with. With it
    (``{kind, rate, seed}``, the config's ``data.inject_noise`` block): CIFAR-10's
    clean labels with that noise injected, which requires ``clean_label``.
    """
    k = len(ds.classes)
    if inject is None:
        return LabelSource(ds.noisy_labels, ds.clean_labels, k, f"CIFAR-10N {ds.label_set}")
    if ds.label_set != "clean_label":
        raise ValueError("inject_noise requires data.label_set: clean_label")
    noisy, flipped = inject_noise(
        ds.clean_labels, make_noise_matrix(k=k, **inject), seed=inject["seed"]
    )
    return LabelSource(
        noisy,
        ds.clean_labels,
        k,
        f"SYNTHETIC: clean_label + injected {inject['kind']} noise "
        f"(rate={inject['rate']}, seed={inject['seed']}, {int(flipped.sum())} labels flipped); "
        "not a CIFAR-10N human label set",
    )


def _check_labels(name: str, arr: np.ndarray, k: int) -> None:
    if arr.ndim != 1 or arr.size == 0 or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"{name} must be a non-empty 1-D integer array, got {arr.dtype} {arr.shape}"
        )
    if arr.min() < 0 or arr.max() >= k:
        raise ValueError(f"{name} must be in [0, {k}), got [{arr.min()}, {arr.max()}]")
