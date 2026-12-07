"""The true labels never reach cross_val_pred_probs.

Method: run experiments/make_pred_probs.py twice on a small fake dataset. The
labels to train on and the images are the same both times; every copy of the true
labels is different. If the true labels reached cross-validation in any form (as
labels, inside the features, through a hyperparameter), its inputs would differ
between the two runs. Only data loading and the ResNet are faked; the script's own
code and the cross-validation are real.
"""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import joblib
import numpy as np
import pytest

import lq.data.labels
from lq.data.cifar10n import CIFAR10N
from lq.data.runs import load_run
from lq.probs.cv import cross_val_pred_probs

N, K = 150, 3
RNG = np.random.default_rng(0)
LABELS = RNG.permutation(np.repeat(np.arange(K), N // K))  # trained on in every run
IMAGES = RNG.integers(0, 256, size=(N, 4, 4, 3), dtype=np.uint8)
TRUTHS = [RNG.integers(0, K, size=N) for _ in range(2)]  # what varies between runs


@pytest.fixture
def script():
    path = Path(__file__).resolve().parents[1] / "experiments" / "make_pred_probs.py"
    spec = importlib.util.spec_from_file_location("make_pred_probs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_script(script, monkeypatch, out, synthetic, truth, leak=None):
    """Run the experiment; return (cross_val_pred_probs's arguments, their hash, the saved run).

    ``leak`` deliberately sends the true labels into training, to test the test.
    """
    data = {"root": "unused", "label_set": "clean_label" if synthetic else "aggre_label"}
    if synthetic:
        data["inject_noise"] = {"kind": "uniform", "rate": 0.2, "seed": 0}
    cfg = {
        "seed": 0,
        "data": data,
        "features": {
            "batch_size": 8,
            "device": "cpu",
            "image_size": 224,
            "cache": str(out / "features.npy"),  # per run, so a cache can't hide a leak
        },
        "cv": {
            "n_splits": 3,
            "inner_splits": 2,
            "logreg_Cs": [0.001, 0.01, 0.1],
            "logreg_max_iter": 500,
            "n_jobs": 1,
        },
        "out_dir": str(out / "run"),
    }
    seen = []

    def spy(*args, **kwargs):
        arguments = dict(inspect.signature(cross_val_pred_probs).bind(*args, **kwargs).arguments)
        seen.append((arguments, joblib.hash(arguments)))
        return cross_val_pred_probs(*args, **kwargs)

    def fake_load(root, label_set):
        noisy = truth if synthetic else LABELS  # loading clean_label gives the truth
        return CIFAR10N(IMAGES, noisy, truth, label_set, classes=("a", "b", "c"))

    def fake_extract(images, *args):
        feats = images.reshape(len(images), -1).astype(np.float32)
        return np.c_[feats, truth.astype(np.float32)] if leak == "features" else feats

    with monkeypatch.context() as m:
        m.setattr(script, "load_cifar10n", fake_load)
        m.setattr(script, "extract_resnet50_features", fake_extract)
        m.setattr(script, "cross_val_pred_probs", spy)
        # Injected noise is computed from the truth, so hold its result fixed instead.
        m.setattr(lq.data.labels, "inject_noise", lambda clean, T, seed: (LABELS, LABELS != clean))
        if leak == "labels":
            m.setattr(
                script,
                "cifar10n_label_source",
                lambda ds, inject: lq.data.labels.LabelSource(truth, truth, K, "leak"),
            )
        script.make_pred_probs(cfg, Path("test.yaml"))

    assert len(seen) == 1, "expected exactly one cross_val_pred_probs call"
    return *seen[0], load_run(out / "run")


def run_twice(script, monkeypatch, tmp_path, synthetic, leak=None):
    return [
        run_script(script, monkeypatch, tmp_path / str(i), synthetic, truth, leak)
        for i, truth in enumerate(TRUTHS)
    ]


@pytest.mark.filterwarnings("ignore:fold .* is at the grid edge")
@pytest.mark.parametrize("synthetic", [False, True], ids=["human", "synthetic"])
def test_true_labels_do_not_affect_cross_validation(script, monkeypatch, tmp_path, synthetic):
    (args_a, hash_a, run_a), (args_b, hash_b, run_b) = run_twice(
        script, monkeypatch, tmp_path, synthetic
    )
    # the two runs really did have different true labels...
    np.testing.assert_array_equal(run_a.true_labels, TRUTHS[0])
    np.testing.assert_array_equal(run_b.true_labels, TRUTHS[1])
    # ...yet cross-validation got exactly the same inputs, and gave the same outputs
    assert hash_a == hash_b
    for args in (args_a, args_b):
        np.testing.assert_array_equal(args["labels"], LABELS)
    np.testing.assert_array_equal(run_a.pred_probs, run_b.pred_probs)
    np.testing.assert_array_equal(run_a.fold_ids, run_b.fold_ids)


@pytest.mark.filterwarnings("ignore:fold .* is at the grid edge")
@pytest.mark.parametrize("leak", ["labels", "features"])
@pytest.mark.parametrize("synthetic", [False, True], ids=["human", "synthetic"])
def test_the_check_fires_on_a_leak(script, monkeypatch, tmp_path, synthetic, leak):
    """Positive control: the same comparison catches true labels that do get through."""
    (_, hash_a, _), (_, hash_b, _) = run_twice(script, monkeypatch, tmp_path, synthetic, leak)
    assert hash_a != hash_b
