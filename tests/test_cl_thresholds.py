"""lq.cl.thresholds.per_class_thresholds(labels, pred_probs) -> (k,) float, vs. cleanlab.

Eqn. 2. cleanlab's behaviour is documented in tests/cleanlab_oracle.py. Skips only
while lq/cl/thresholds.py does not exist (see tests/conftest.py).
"""

from __future__ import annotations

import cleanlab
import numpy as np
import pytest
from cleanlab.count import get_confident_thresholds
from cleanlab_oracle import CLEANLAB_VERSION, RANDOM_CASES, make_inputs


@pytest.fixture(autouse=True)
def pinned_cleanlab():
    assert cleanlab.__version__ == CLEANLAB_VERSION


@pytest.mark.parametrize("case", RANDOM_CASES, ids=lambda c: f"seed{c[0]}-k{c[2]}")
def test_thresholds_match_cleanlab(case, per_class_thresholds):
    labels, pred_probs = make_inputs(*case)
    t = np.asarray(per_class_thresholds(labels, pred_probs))
    assert t.shape == (pred_probs.shape[1],)
    np.testing.assert_allclose(t, get_confident_thresholds(labels, pred_probs), rtol=0, atol=1e-12)


def test_thresholds_hand_computed(per_class_thresholds):
    labels = np.array([0, 0, 1, 1, 1])
    pred_probs = np.array([[0.9, 0.1], [0.5, 0.5], [0.2, 0.8], [0.4, 0.6], [0.3, 0.7]])
    expected = [0.7, 0.7]  # mean(0.9, 0.5), mean(0.8, 0.6, 0.7)
    np.testing.assert_allclose(per_class_thresholds(labels, pred_probs), expected)
    np.testing.assert_allclose(get_confident_thresholds(labels, pred_probs), expected)
