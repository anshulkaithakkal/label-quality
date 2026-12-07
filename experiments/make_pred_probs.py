"""Write out-of-sample pred_probs for the CIFAR-10N training set.

Usage:
    python experiments/make_pred_probs.py --config configs/cifar10n_resnet50.yaml

Outputs (in ``out_dir``):
    pred_probs.npy   (50000, 10) float64, each row from a model that never saw it
    fold_ids.npy     (50000,)    which held-out fold produced each row
    labels.npy       (50000,)    the noisy labels the models were trained on
    true_labels.npy  (50000,)    CIFAR-10's labels, for evaluation only (never trained on)
    config.json      resolved config + seed, label set, class counts, versions, git commit

Synthetic mode: if the config has a ``data.inject_noise`` block, ``data.label_set``
must be ``clean_label``; noise of the given ``kind`` (uniform | class_conditional)
and ``rate`` is injected with ``seed`` (see ``lq.noise``) and the models are
trained on the result.

Read the outputs back with ``lq.data.runs.load_run``, which also derives the error
mask and noise matrix from ``labels`` and ``true_labels``.
"""

from __future__ import annotations

import argparse
import platform
import random
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
import sklearn
import torch
import yaml

from lq.data.cifar10n import load_cifar10n
from lq.data.labels import cifar10n_label_source
from lq.data.runs import Run, save_run
from lq.probs.cv import cross_val_pred_probs
from lq.probs.features import (
    BACKBONE,
    WEIGHTS,
    extract_resnet50_features,
    feature_cache_path,
    resolve_device,
)
from lq.probs.models import tuned_logreg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def git_state() -> dict:
    """Commit hash of this repo, and whether tracked files differ from it (None if no git)."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    try:
        return {
            "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}


def fold_report(models, feats, labels, fold_ids, Cs) -> list[dict]:
    """Chosen C and training-fold accuracy on the noisy labels, per outer fold."""
    rows = []
    for fold, m in enumerate(models):
        train = fold_ids != fold
        C = float(m.best_params_["logreg__C"])
        rows.append(
            {
                "fold": fold,
                "C": C,
                "C_at_grid_edge": C in (min(Cs), max(Cs)),
                "train_acc_noisy": float((m.predict(feats[train]) == labels[train]).mean()),
            }
        )
    return rows


def check_memorisation(per_fold: list[dict], expected_noise_rate: float | None) -> None:
    """Warn if a fold fits the noisy labels better than they can be correct."""
    for row in per_fold:
        if row["C_at_grid_edge"]:
            warnings.warn(
                f"fold {row['fold']}: chosen C={row['C']} is at the grid edge", stacklevel=2
            )
        if expected_noise_rate is None:
            continue
        ceiling = 1.0 - expected_noise_rate
        if row["train_acc_noisy"] > ceiling:
            warnings.warn(
                f"fold {row['fold']}: training accuracy on noisy labels "
                f"{row['train_acc_noisy']:.4f} > 1 - expected_noise_rate = {ceiling:.4f}; "
                "the model is likely memorising label noise (increase regularisation)",
                stacklevel=2,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    make_pred_probs(yaml.safe_load(args.config.read_text()), args.config)


def make_pred_probs(cfg: dict, config_path: Path) -> None:
    seed_everything(cfg["seed"])
    git = git_state()  # at start: the code this run loaded, even if commits land meanwhile

    ds = load_cifar10n(cfg["data"]["root"], cfg["data"]["label_set"])
    source = cifar10n_label_source(ds, cfg["data"].get("inject_noise"))
    # Train on source.labels only; source.true_labels is just saved for evaluation.
    labels, k = source.labels, source.n_classes
    print(f"Loaded {len(labels)} images; k={k}; labels: {source.description}")

    # Features: deterministic given backbone, weights and image size, so cache on those.
    fcfg = cfg["features"]
    cache = feature_cache_path(fcfg["cache"], fcfg["image_size"])
    feature_device = None
    if cache.exists():
        feats = np.load(cache)
        print(f"Loaded cached features {cache} {feats.shape}")
    else:
        feature_device = str(resolve_device(fcfg["device"]))
        print(f"Extracting ResNet-50 features on {feature_device} ...")
        t0 = time.time()
        feats = extract_resnet50_features(
            ds.images, fcfg["batch_size"], fcfg["device"], fcfg["image_size"]
        )
        print(f"  done in {time.time() - t0:.0f}s")
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, feats)

    ccfg = cfg["cv"]
    model = tuned_logreg(
        Cs=ccfg["logreg_Cs"],
        inner_splits=ccfg["inner_splits"],
        seed=cfg["seed"],
        max_iter=ccfg["logreg_max_iter"],
        n_jobs=ccfg["n_jobs"],
    )
    print(
        f"{ccfg['n_splits']}-fold CV, C chosen per fold by {ccfg['inner_splits']}-fold "
        f"inner CV over {ccfg['logreg_Cs']} ..."
    )
    t0 = time.time()
    pred_probs, fold_ids, models = cross_val_pred_probs(
        feats,
        labels,
        model,
        n_splits=ccfg["n_splits"],
        seed=cfg["seed"],
        n_classes=k,
        return_models=True,
    )
    print(f"  done in {time.time() - t0:.0f}s")

    per_fold = fold_report(models, feats, labels, fold_ids, ccfg["logreg_Cs"])
    for row in per_fold:
        print(f"  fold {row['fold']}: C={row['C']}")
    check_memorisation(per_fold, cfg.get("sanity", {}).get("expected_noise_rate"))

    resolved = {
        **cfg,
        "config_path": str(config_path),
        "n": int(len(labels)),
        "k": k,
        "noisy_label_class_counts": np.bincount(labels, minlength=k).tolist(),
        "backbone": BACKBONE,
        "backbone_weights": str(WEIGHTS),
        "feature_cache": str(cache),
        **git,
        "per_fold": per_fold,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "feature_device": feature_device,  # None = features loaded from cache
        },
    }
    out = cfg["out_dir"]
    save_run(out, Run(**vars(source), pred_probs=pred_probs, fold_ids=fold_ids, config=resolved))
    print(f"Wrote run to {out}: pred_probs {pred_probs.shape}")


if __name__ == "__main__":
    main()
