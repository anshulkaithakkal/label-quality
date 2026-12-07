"""lq.cl.confident_joint.confident_joint(labels, pred_probs, thresholds) -> (k, k) int vs. cleanlab.

Eqn. 1. cleanlab's behaviour is documented in tests/cleanlab_oracle.py. Skips only
while lq/cl/confident_joint.py does not exist (see tests/conftest.py).
"""

from __future__ import annotations

import cleanlab
import numpy as np
import pytest
from cleanlab.count import get_confident_thresholds
from cleanlab_oracle import (
    CLEANLAB_VERSION,
    RANDOM_CASES,
    assert_matches,
    cleanlab_cj,
    make_inputs,
)


@pytest.fixture(autouse=True)
def pinned_cleanlab():
    assert cleanlab.__version__ == CLEANLAB_VERSION


@pytest.mark.parametrize("case", RANDOM_CASES, ids=lambda c: f"seed{c[0]}-k{c[2]}")
def test_confident_joint_matches_cleanlab(case, confident_joint):
    labels, pred_probs = make_inputs(*case)
    t = get_confident_thresholds(labels, pred_probs)  # isolate Eqn. 1 from Eqn. 2
    assert_matches(confident_joint(labels, pred_probs, t), cleanlab_cj(labels, pred_probs, t))


def test_rows_sum_to_counted_examples_only(confident_joint):
    """Every counted example lands in the row of its given label."""
    labels, pred_probs = make_inputs(*RANDOM_CASES[0])
    cj = np.asarray(
        confident_joint(labels, pred_probs, get_confident_thresholds(labels, pred_probs))
    )
    assert (cj.sum(axis=1) <= np.bincount(labels, minlength=cj.shape[0])).all()


def test_all_clean_data_is_diagonal(confident_joint):
    labels = np.repeat(np.arange(3), [4, 3, 5])
    pred_probs = np.full((12, 3), 0.05)
    pred_probs[np.arange(12), labels] = 0.9
    t = get_confident_thresholds(labels, pred_probs)
    cj = confident_joint(labels, pred_probs, t)
    np.testing.assert_array_equal(cj, np.diag([4, 3, 5]))
    assert_matches(cj, cleanlab_cj(labels, pred_probs, None))


def test_row_above_no_threshold_is_not_counted(confident_joint):
    labels = np.array([0])
    pred_probs = np.array([[0.5, 0.5]])
    t = np.array([0.9, 0.9])
    cj = confident_joint(labels, pred_probs, t)
    np.testing.assert_array_equal(cj, np.zeros((2, 2), dtype=int))  # raw Eqn. 1
    np.testing.assert_array_equal(cleanlab_cj(labels, pred_probs, t), np.eye(2, dtype=int))
    assert_matches(cj, cleanlab_cj(labels, pred_probs, t))


def test_class_with_nothing_confidently_counted(confident_joint):
    """Class 2's column (and diagonal) stays 0 in the raw joint; cleanlab clips it to 1."""
    labels = np.array([0, 1, 2])
    pred_probs = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.6, 0.1, 0.3]])
    t = np.array([0.5, 0.5, 0.5])  # row 2 (labeled 2) is confidently class 0 only
    expected_raw = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0]])
    cj = confident_joint(labels, pred_probs, t)
    np.testing.assert_array_equal(cj, expected_raw)
    assert_matches(cj, cleanlab_cj(labels, pred_probs, t))


def test_threshold_equality_counts(confident_joint):
    """p == t exactly is counted (>=, not >), in both Eqn. 1 and cleanlab."""
    labels = np.array([0])
    pred_probs = np.array([[0.6, 0.4]])
    t = np.array([0.7, 0.4])  # class 1 exactly at threshold, class 0 below
    expected = np.array([[0, 1], [0, 0]])
    np.testing.assert_array_equal(confident_joint(labels, pred_probs, t), expected)
    assert_matches(expected, cleanlab_cj(labels, pred_probs, t))


def test_collision_tie_picks_lowest_index(confident_joint):
    labels = np.array([2])
    pred_probs = np.array([[0.4, 0.4, 0.2]])
    t = np.array([0.3, 0.3, 0.5])  # classes 0 and 1 above, tied
    expected = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(confident_joint(labels, pred_probs, t), expected)
    assert_matches(expected, cleanlab_cj(labels, pred_probs, t))


def test_collision_global_argmax_below_threshold(confident_joint):
    """Documented divergence: Eqn. 1 vs cleanlab's collision rule.

    Classes 1 and 2 are above threshold; the global argmax (class 0) is not.
    Eqn. 1 picks argmax over {1, 2} -> class 1. cleanlab picks the global
    argmax -> class 0. Either is accepted; say which you chose in your docstring.
    """
    labels = np.array([0])
    pred_probs = np.array([[0.40, 0.31, 0.29]])
    t = np.array([0.5, 0.3, 0.25])
    eqn1 = np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]])
    cleanlab_rule = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]])
    # pin the oracle's behaviour (raw count + diagonal clip)
    np.testing.assert_array_equal(cleanlab_cj(labels, pred_probs, t), np.eye(3, dtype=int))
    cj = np.asarray(confident_joint(labels, pred_probs, t))
    assert np.array_equal(cj, eqn1) or np.array_equal(cj, cleanlab_rule), cj


# ------------------ the two functions together (skip while either file is missing)


@pytest.mark.parametrize("case", RANDOM_CASES, ids=lambda c: f"seed{c[0]}-k{c[2]}")
def test_end_to_end_with_own_thresholds(case, per_class_thresholds, confident_joint):
    labels, pred_probs = make_inputs(*case)
    cj = confident_joint(labels, pred_probs, per_class_thresholds(labels, pred_probs))
    assert_matches(cj, cleanlab_cj(labels, pred_probs, None))


def test_class_with_no_labeled_examples(per_class_thresholds, confident_joint):
    """No example is labeled 2: cleanlab sets t_2 = 2, so nothing is counted into class 2.

    How per_class_thresholds represents t_2 is your call (document it); this
    only requires that the confident joint never counts anything into class 2.
    """
    labels = np.array([0, 0, 1, 1])
    pred_probs = np.array([[0.7, 0.1, 0.2], [0.2, 0.1, 0.7], [0.1, 0.8, 0.1], [0.1, 0.6, 0.3]])
    t = per_class_thresholds(labels, pred_probs)
    np.testing.assert_allclose(np.asarray(t)[:2], get_confident_thresholds(labels, pred_probs)[:2])
    cj = np.asarray(confident_joint(labels, pred_probs, t))
    assert cj[:, 2].sum() == 0 and cj[2, :].sum() == 0
    np.testing.assert_array_equal(cj[:2, :2], cleanlab_cj(labels, pred_probs, None)[:2, :2])
