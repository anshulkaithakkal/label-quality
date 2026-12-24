"""cleanlab 2.9.0 as the oracle for Anshul's hand-written Confident Learning core.

Shared by tests/test_cl_thresholds.py and tests/test_cl_confident_joint.py.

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

import numpy as np
from cleanlab.count import compute_confident_joint, get_confident_thresholds

CLEANLAB_VERSION = "2.9.0"  # the version the behaviour above was read from
TOL_BAND = 1e-6  # cleanlab's ">= threshold - 1e-6"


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
