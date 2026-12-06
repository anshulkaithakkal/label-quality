"""CIFAR-10N loader checks. Skipped until the data has been downloaded."""

from pathlib import Path

import numpy as np
import pytest

from lq.data.cifar10n import LABEL_SETS, load_cifar10n, load_label_file

ROOT = Path("data")
LABEL_FILE = ROOT / "cifar10n" / "CIFAR-10_human.pt"
CIFAR_DIR = ROOT / "cifar10" / "cifar-10-batches-py"


@pytest.mark.skipif(not LABEL_FILE.exists(), reason="run make_pred_probs.py first")
def test_label_file_keys_and_shapes():
    labels = load_label_file(LABEL_FILE)
    assert set(labels) == set(LABEL_SETS)
    for arr in labels.values():
        assert arr.shape == (50_000,) and arr.dtype == np.int64
        assert arr.min() == 0 and arr.max() == 9


@pytest.mark.skipif(
    not (LABEL_FILE.exists() and CIFAR_DIR.exists()), reason="run make_pred_probs.py first"
)
@pytest.mark.parametrize("label_set", LABEL_SETS)
def test_load_cifar10n_order_matches_torchvision(label_set):
    # load_cifar10n raises if clean_label != torchvision targets on any row.
    ds = load_cifar10n(ROOT, label_set)
    assert ds.images.shape == (50_000, 32, 32, 3) and ds.images.dtype == np.uint8
    assert ds.noisy_labels.shape == (50_000,)
    if label_set == "clean_label":
        np.testing.assert_array_equal(ds.noisy_labels, ds.clean_labels)
