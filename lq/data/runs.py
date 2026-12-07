"""A pred_probs run on disk: everything an evaluation needs, the same for every label source.

labels.npy       (n,)   the labels the models were trained on
true_labels.npy  (n,)   evaluation only; absent if there is no ground truth
pred_probs.npy   (n, k) out-of-sample
fold_ids.npy     (n,)   which held-out fold produced each row
config.json             resolved config
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lq.data.labels import LabelSource


@dataclass(frozen=True, eq=False)
class Run(LabelSource):
    """A ``LabelSource`` plus the predictions made from its ``labels``."""

    pred_probs: np.ndarray
    fold_ids: np.ndarray
    config: dict

    def __post_init__(self) -> None:
        super().__post_init__()
        n, k = len(self.labels), self.n_classes
        if self.pred_probs.shape != (n, k):
            raise ValueError(f"pred_probs must have shape ({n}, {k}), got {self.pred_probs.shape}")
        if self.fold_ids.shape != (n,):
            raise ValueError(f"fold_ids must have shape ({n},), got {self.fold_ids.shape}")
        # nan fails the range comparison too
        if not ((self.pred_probs >= 0) & (self.pred_probs <= 1)).all():
            raise ValueError("pred_probs must all be in [0, 1]")
        if not np.allclose(self.pred_probs.sum(axis=1), 1.0, rtol=0, atol=1e-6):
            raise ValueError("pred_probs rows must sum to 1")


def save_run(run_dir: str | Path, run: Run) -> None:
    out = Path(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_probs.npy", run.pred_probs)
    np.save(out / "fold_ids.npy", run.fold_ids)
    np.save(out / "labels.npy", run.labels)
    if run.true_labels is None:
        (out / "true_labels.npy").unlink(missing_ok=True)  # e.g. left by an earlier run
    else:
        np.save(out / "true_labels.npy", run.true_labels)
    config = {**run.config, "label_source": run.description}
    (out / "config.json").write_text(json.dumps(config, indent=2))


def load_run(run_dir: str | Path) -> Run:
    """Load and validate a run directory."""
    path = Path(run_dir)
    pred_probs = np.load(path / "pred_probs.npy")
    true_path = path / "true_labels.npy"
    config = json.loads((path / "config.json").read_text())
    return Run(
        labels=np.load(path / "labels.npy"),
        true_labels=np.load(true_path) if true_path.exists() else None,
        n_classes=pred_probs.shape[1],
        description=config.get("label_source", "not recorded"),  # older human-label runs
        pred_probs=pred_probs,
        fold_ids=np.load(path / "fold_ids.npy"),
        config=config,
    )
