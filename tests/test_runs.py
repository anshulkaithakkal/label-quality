"""Label sources and the run directory round trip."""

import json
from dataclasses import replace

import numpy as np
import pytest

from lq.data.cifar10n import CIFAR10N
from lq.data.labels import LabelSource, cifar10n_label_source
from lq.data.runs import Run, load_run, save_run
from lq.noise import make_noise_matrix

K = 3
TRUE = np.repeat(np.arange(K), 100)
NOISY = np.where(np.arange(300) % 10 == 0, (TRUE + 1) % K, TRUE)  # 10 of each class flipped


def dataset(label_set, noisy):
    images = np.zeros((300, 2, 2, 3), np.uint8)
    return CIFAR10N(images, noisy, TRUE, label_set, classes=("a", "b", "c"))


def make_run(**changes):
    probs = np.full((300, K), 1 / K)
    base = Run(NOISY, TRUE, K, "test labels", probs, np.arange(300) % 5, {"seed": 0})
    return replace(base, **changes)


def test_human_labels():
    s = cifar10n_label_source(dataset("aggre_label", NOISY))
    np.testing.assert_array_equal(s.labels, NOISY)
    np.testing.assert_array_equal(s.true_labels, TRUE)
    assert s.n_classes == K and "aggre_label" in s.description


@pytest.mark.parametrize("kind", ["uniform", "class_conditional"])
def test_synthetic_labels(kind):
    spec = {"kind": kind, "rate": 0.2, "seed": 0}
    s = cifar10n_label_source(dataset("clean_label", TRUE), spec)
    np.testing.assert_array_equal(s.true_labels, TRUE)
    assert s.error_mask.sum() == 60
    assert s.description.startswith(f"SYNTHETIC: clean_label + injected {kind} noise")
    # realized noise matches the requested matrix up to rounding (100 examples per class)
    np.testing.assert_allclose(s.noise_matrix, make_noise_matrix(kind, K, 0.2, 0), atol=0.01)


def test_injecting_noise_into_noisy_labels_raises():
    with pytest.raises(ValueError, match="clean_label"):
        cifar10n_label_source(
            dataset("aggre_label", NOISY), {"kind": "uniform", "rate": 0.2, "seed": 0}
        )


def test_error_mask_and_noise_matrix():
    s = LabelSource(np.array([0, 0, 1, 1]), np.array([0, 0, 0, 1]), 3, "")
    np.testing.assert_array_equal(s.error_mask, [False, False, True, False])
    nan = np.nan  # no example is truly class 2
    np.testing.assert_allclose(s.noise_matrix, [[2 / 3, 0, nan], [1 / 3, 1, nan], [0, 0, nan]])


def test_no_ground_truth():
    s = LabelSource(NOISY, None, K, "")
    assert s.error_mask is None and s.noise_matrix is None


@pytest.mark.parametrize("true_labels", [TRUE, None])
def test_round_trip(tmp_path, true_labels):
    run = make_run(true_labels=true_labels)
    save_run(tmp_path, run)
    back = load_run(tmp_path)
    for name in ("labels", "true_labels", "pred_probs", "fold_ids"):
        np.testing.assert_array_equal(getattr(back, name), getattr(run, name))
    assert (back.n_classes, back.description) == (K, "test labels")
    assert back.config == {"seed": 0, "label_source": "test labels"}


def test_saving_without_ground_truth_removes_an_earlier_runs(tmp_path):
    save_run(tmp_path, make_run())
    save_run(tmp_path, make_run(true_labels=None))
    assert load_run(tmp_path).true_labels is None


def test_loads_runs_saved_before_label_source_was_recorded(tmp_path):
    save_run(tmp_path, make_run())
    (tmp_path / "config.json").write_text(json.dumps({"seed": 0}))
    assert load_run(tmp_path).description == "not recorded"


@pytest.mark.parametrize(
    "bad",
    [
        {"labels": NOISY[:-1]},
        {"labels": NOISY.astype(float)},
        {"labels": NOISY + K},
        {"true_labels": TRUE[:-1]},
        {"true_labels": TRUE - 1},
        {"pred_probs": np.full((300, K + 1), 1 / (K + 1))},
        {"pred_probs": np.full((300, K), 0.5)},
        {"pred_probs": np.full((300, K), np.nan)},
        {"pred_probs": np.tile([1.5, -0.5, 0.0], (300, 1))},
        {"fold_ids": np.zeros(299, int)},
    ],
)
def test_invalid_run_raises(bad):
    with pytest.raises(ValueError):
        make_run(**bad)
