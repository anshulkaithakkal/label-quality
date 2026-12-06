"""Anshul's Confident Learning core vs. cleanlab 2.9.0 (the only oracle).

Functions under test (written by hand in lq/cl/; this module is skipped only
while neither file exists, after that any import error is a failure):

    lq.cl.thresholds.per_class_thresholds(labels, pred_probs) -> (k,) float
    lq.cl.confident_joint.confident_joint(labels, pred_probs, thresholds) -> (k, k) int

Paper: Northcutt, Jiang & Chuang, arXiv:1911.00068v6, Sec. 3.1, Eqn. 2
(t_j = mean self-confidence of examples labeled j) and Eqn. 1 (C[i][j] counts
examples labeled i whose p_j >= t_j, collisions resolved by argmax over the
classes that are above their thresholds; rows = given label, cols = guessed
true label).

How cleanlab 2.9.0 does it (read from cleanlab/count.py in the pinned
version: ``get_confident_thresholds`` and ``compute_confident_joint``):

* Thresholds: ``np.mean(pred_probs[:, k][labels == k])`` per class. A class
  with no labeled examples gets ``BIG_VALUE = 2`` so nothing is ever counted
  into it. All thresholds are then clipped below at
  ``CONFIDENT_THRESHOLDS_LOWER_BOUND = 2e-6``.
* ``>=`` vs ``>``: ``pred_probs >= thresholds - 1e-6``, i.e. ``>=`` with a 1e-6
  tolerance band. A probability within 1e-6 *below* a threshold still counts
  for cleanlab but not under a strict Eqn. 1 ``>=``. The random fixtures below
  assert that no probability is within 1e-6 of its threshold, so this never
  matters there.
* Collisions (2+ classes above threshold): cleanlab takes the *global*
  ``pred_probs.argmax(axis=1)``, even if that class is itself below its
  threshold. Eqn. 1 takes the argmax over the above-threshold classes only.
  These disagree only when the global argmax is below its own threshold; the
  random fixtures assert that never happens, and
  ``test_collision_global_argmax_below_threshold`` documents the divergence
  (either rule is accepted there).
* Ties: ``np.argmax`` picks the lowest class index. Eqn. 1 does not say; the
  tie test requires the lowest index, matching cleanlab.
* Exactly one class above threshold: that class.
* No class above threshold: the row is dropped (not counted anywhere).
* Diagonal: even with ``calibrate=False``, cleanlab clips the diagonal to >= 1
  ("guarantee at least one correctly labeled example in every class"). A raw
  Eqn. 1 confident joint can have zeros there, so comparisons apply that same
  clip to your result before comparing the diagonal (see ``assert_matches``).
"""

from __future__ import annotations

from pathlib import Path

import cleanlab
import numpy as np
import pytest
from cleanlab.count import compute_confident_joint, get_confident_thresholds

# Decide by file existence, not by catching ImportError: a typo or misnamed
# function in existing code must fail here, not look like "not written yet".
CL_DIR = Path(__file__).resolve().parents[1] / "lq" / "cl"
if not any((CL_DIR / name).is_file() for name in ("thresholds.py", "confident_joint.py")):
    pytest.skip(
        "lq/cl/thresholds.py and lq/cl/confident_joint.py not written yet",
        allow_module_level=True,
    )

from lq.cl.confident_joint import confident_joint  # noqa: E402
from lq.cl.thresholds import per_class_thresholds  # noqa: E402

assert cleanlab.__version__ == "2.9.0", "oracle behaviour above was read from cleanlab 2.9.0"

TOL_BAND = 1e-6  # cleanlab's ">= threshold - 1e-6"


# ---------------------------------------------------------------- helpers


def cleanlab_cj(labels, pred_probs, thresholds):
    return compute_confident_joint(labels, pred_probs, thresholds=thresholds, calibrate=False)


def assert_matches(cj, cj_cleanlab):
    """Equal off the diagonal; equal on it after cleanlab's clip-to-1."""
    cj = np.asarray(cj)
    k = cj_cleanlab.shape[0]
    assert cj.shape == (k, k)
    assert np.issubdtype(cj.dtype, np.integer), cj.dtype
    assert (cj >= 0).all()
    off = ~np.eye(k, dtype=bool)
    np.testing.assert_array_equal(cj[off], cj_cleanlab[off])
    np.testing.assert_array_equal(np.maximum(np.diag(cj), 1), np.diag(cj_cleanlab))


def make_inputs(seed: int, n: int, k: int, noise: float, alpha: float, signal: float):
    """Random labels + pred_probs on which Eqn. 1 and cleanlab must agree exactly.

    Rows are drawn, then rows that violate either guard are dropped and the
    (cleanlab) thresholds recomputed until both guards hold for every row:
      1. no probability within 1e-6 of its class threshold (tolerance band);
      2. no collision row (2+ classes above threshold) whose global argmax is
         below its own threshold -- the only case where the two collision
         rules differ.
    Rows above no threshold and ordinary collisions are kept. These guards use
    cleanlab's thresholds to filter *inputs*; they never build a confident joint.
    """
    rng = np.random.default_rng(seed)
    true = rng.integers(0, k, size=n)
    pred_probs = rng.dirichlet(np.full(k, alpha), size=n)
    pred_probs[np.arange(n), true] += signal  # pull towards the true class
    pred_probs /= pred_probs.sum(axis=1, keepdims=True)
    flip = rng.random(n) < noise
    labels = np.where(flip, rng.integers(0, k, size=n), true)

    for _ in range(50):
        t = get_confident_thresholds(labels, pred_probs)
        near = (np.abs(pred_probs - t) <= TOL_BAND).any(axis=1)
        n_above = (pred_probs >= t).sum(axis=1)
        top = pred_probs.argmax(axis=1)
        argmax_below = pred_probs[np.arange(len(labels)), top] < t[top]
        keep = ~(near | ((n_above >= 2) & argmax_below))
        if keep.all():
            assert len(np.unique(labels)) == k, "fixture lost a class"
            return labels, pred_probs
        labels, pred_probs = labels[keep], pred_probs[keep]
    raise RuntimeError("fixture guards did not converge")


RANDOM_CASES = [
    # (seed, n, k, label noise, dirichlet alpha, signal towards true class)
    (0, 500, 5, 0.2, 1.0, 0.3),
    (1, 1000, 10, 0.3, 0.5, 0.3),
    (2, 300, 3, 0.1, 2.0, 0.3),
    (3, 400, 2, 0.25, 1.0, 0.3),  # k = 2
]


# ------------------------------------------------------------- thresholds


@pytest.mark.parametrize("case", RANDOM_CASES, ids=lambda c: f"seed{c[0]}-k{c[2]}")
def test_thresholds_match_cleanlab(case):
    labels, pred_probs = make_inputs(*case)
    t = np.asarray(per_class_thresholds(labels, pred_probs))
    assert t.shape == (pred_probs.shape[1],)
    np.testing.assert_allclose(t, get_confident_thresholds(labels, pred_probs), rtol=0, atol=1e-12)


def test_thresholds_hand_computed():
    labels = np.array([0, 0, 1, 1, 1])
    pred_probs = np.array([[0.9, 0.1], [0.5, 0.5], [0.2, 0.8], [0.4, 0.6], [0.3, 0.7]])
    expected = [0.7, 0.7]  # mean(0.9, 0.5), mean(0.8, 0.6, 0.7)
    np.testing.assert_allclose(per_class_thresholds(labels, pred_probs), expected)
    np.testing.assert_allclose(get_confident_thresholds(labels, pred_probs), expected)


# -------------------------------------------------------- confident joint


@pytest.mark.parametrize("case", RANDOM_CASES, ids=lambda c: f"seed{c[0]}-k{c[2]}")
def test_confident_joint_matches_cleanlab(case):
    labels, pred_probs = make_inputs(*case)
    t = get_confident_thresholds(labels, pred_probs)  # isolate Eqn. 1 from Eqn. 2
    assert_matches(confident_joint(labels, pred_probs, t), cleanlab_cj(labels, pred_probs, t))


@pytest.mark.parametrize("case", RANDOM_CASES, ids=lambda c: f"seed{c[0]}-k{c[2]}")
def test_end_to_end_with_own_thresholds(case):
    labels, pred_probs = make_inputs(*case)
    cj = confident_joint(labels, pred_probs, per_class_thresholds(labels, pred_probs))
    assert_matches(cj, cleanlab_cj(labels, pred_probs, None))


def test_rows_sum_to_counted_examples_only():
    """Every counted example lands in the row of its given label."""
    labels, pred_probs = make_inputs(*RANDOM_CASES[0])
    cj = np.asarray(confident_joint(labels, pred_probs, per_class_thresholds(labels, pred_probs)))
    assert (cj.sum(axis=1) <= np.bincount(labels, minlength=cj.shape[0])).all()


def test_all_clean_data_is_diagonal():
    labels = np.repeat(np.arange(3), [4, 3, 5])
    pred_probs = np.full((12, 3), 0.05)
    pred_probs[np.arange(12), labels] = 0.9
    t = per_class_thresholds(labels, pred_probs)
    cj = confident_joint(labels, pred_probs, t)
    np.testing.assert_array_equal(cj, np.diag([4, 3, 5]))
    assert_matches(cj, cleanlab_cj(labels, pred_probs, None))


def test_row_above_no_threshold_is_not_counted():
    labels = np.array([0])
    pred_probs = np.array([[0.5, 0.5]])
    t = np.array([0.9, 0.9])
    cj = confident_joint(labels, pred_probs, t)
    np.testing.assert_array_equal(cj, np.zeros((2, 2), dtype=int))  # raw Eqn. 1
    np.testing.assert_array_equal(cleanlab_cj(labels, pred_probs, t), np.eye(2, dtype=int))
    assert_matches(cj, cleanlab_cj(labels, pred_probs, t))


def test_class_with_nothing_confidently_counted():
    """Class 2's column (and diagonal) stays 0 in the raw joint; cleanlab clips it to 1."""
    labels = np.array([0, 1, 2])
    pred_probs = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.6, 0.1, 0.3]])
    t = np.array([0.5, 0.5, 0.5])  # row 2 (labeled 2) is confidently class 0 only
    expected_raw = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0]])
    cj = confident_joint(labels, pred_probs, t)
    np.testing.assert_array_equal(cj, expected_raw)
    assert_matches(cj, cleanlab_cj(labels, pred_probs, t))


def test_class_with_no_labeled_examples():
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


def test_threshold_equality_counts():
    """p == t exactly is counted (>=, not >), in both Eqn. 1 and cleanlab."""
    labels = np.array([0])
    pred_probs = np.array([[0.6, 0.4]])
    t = np.array([0.7, 0.4])  # class 1 exactly at threshold, class 0 below
    expected = np.array([[0, 1], [0, 0]])
    np.testing.assert_array_equal(confident_joint(labels, pred_probs, t), expected)
    assert_matches(expected, cleanlab_cj(labels, pred_probs, t))


def test_collision_tie_picks_lowest_index():
    labels = np.array([2])
    pred_probs = np.array([[0.4, 0.4, 0.2]])
    t = np.array([0.3, 0.3, 0.5])  # classes 0 and 1 above, tied
    expected = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(confident_joint(labels, pred_probs, t), expected)
    assert_matches(expected, cleanlab_cj(labels, pred_probs, t))


def test_collision_global_argmax_below_threshold():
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
