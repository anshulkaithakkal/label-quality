"""Write out-of-sample pred_probs for the CIFAR-10N training set.

Usage:
    python experiments/make_pred_probs.py --config configs/cifar10n_resnet50.yaml

Outputs (in ``out_dir``):
    pred_probs.npy   (50000, 10) float64, each row from a model that never saw it
    fold_ids.npy     (50000,)    which held-out fold produced each row
    labels.npy       (50000,)    the noisy labels the models were trained on
    config.json      resolved config + seed, label set, class counts, versions, git commit

Synthetic mode: if the config has a ``data.inject_noise`` block, ``data.label_set``
must be ``clean_label``; noise of the given ``kind`` (uniform | class_conditional)
and ``rate`` is injected with ``seed`` (see ``lq.noise``) and the models are
trained on the result. Also written then:
    error_mask.npy   (50000,) bool, True where the label was flipped
    noise_matrix.npy (10, 10) P(noisy = i | true = j)
"""

from __future__ import annotations

import argparse
import json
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
from lq.noise import class_conditional_noise_matrix, inject_noise, uniform_noise_matrix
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


def make_synthetic_labels(
    clean: np.ndarray, spec: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """clean labels + injected noise -> (noisy_labels, error_mask, noise_matrix)."""
    k = int(clean.max()) + 1
    if spec["kind"] == "uniform":
        T = uniform_noise_matrix(k, spec["rate"])
    elif spec["kind"] == "class_conditional":
        T = class_conditional_noise_matrix(
            k, spec["rate"], seed=spec["seed"], concentration=spec.get("concentration", 1.0)
        )
    else:
        raise ValueError(f"unknown noise kind {spec['kind']!r}")
    noisy, mask = inject_noise(clean, T, seed=spec["seed"])
    return noisy, mask, T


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
    cfg = yaml.safe_load(args.config.read_text())
    seed_everything(cfg["seed"])
    git = git_state()  # at start: the code this run loaded, even if commits land meanwhile

    ds = load_cifar10n(cfg["data"]["root"], cfg["data"]["label_set"])
    labels = ds.noisy_labels
    k = int(labels.max()) + 1
    print(f"Loaded {len(labels)} images; label set {ds.label_set!r}; k={k}")

    synthetic = cfg["data"].get("inject_noise")
    if synthetic is not None:
        if ds.label_set != "clean_label":
            raise ValueError("inject_noise requires data.label_set: clean_label")
        labels, error_mask, noise_matrix = make_synthetic_labels(labels, synthetic)
        print(
            f"SYNTHETIC: clean_label + injected {synthetic['kind']} noise, "
            f"rate={synthetic['rate']}, seed={synthetic['seed']}; "
            f"{int(error_mask.sum())} labels flipped"
        )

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

    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_probs.npy", pred_probs)
    np.save(out / "fold_ids.npy", fold_ids)
    np.save(out / "labels.npy", labels)
    resolved = {
        **cfg,
        "config_path": str(args.config),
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
    if synthetic is not None:
        np.save(out / "error_mask.npy", error_mask)
        np.save(out / "noise_matrix.npy", noise_matrix)
        resolved["label_source"] = (
            f"SYNTHETIC: clean_label + injected {synthetic['kind']} noise "
            f"(rate={synthetic['rate']}, seed={synthetic['seed']}); not a CIFAR-10N human label set"
        )
        resolved["n_flipped"] = int(error_mask.sum())
    (out / "config.json").write_text(json.dumps(resolved, indent=2))
    print(f"Wrote {out}/pred_probs.npy {pred_probs.shape}, fold_ids.npy, labels.npy, config.json")


if __name__ == "__main__":
    main()
