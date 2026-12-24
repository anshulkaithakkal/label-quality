"""Label-error detection metrics and the low-self-confidence baseline.

Detection is scored as set retrieval: the *flagged* examples are compared with
the ground-truth *error mask* (True = the given label is wrong).

Undefined cases return ``nan`` rather than a convention like 0 or 1, so they
can't silently inflate or deflate an average:
    precision is nan when nothing is flagged,
    recall    is nan when there are no errors,
    f1        is nan when either is nan, and 0 when precision + recall == 0.
"""

from __future__ import annotations

import numpy as np


def as_flag_mask(flagged: np.ndarray, n: int) -> np.ndarray:
    """Accept flagged *indices* (int array) or a boolean mask of length ``n``."""
    flagged = np.asarray(flagged)
    if flagged.dtype == bool:
        if flagged.shape != (n,):
            raise ValueError(f"boolean flags must have shape ({n},), got {flagged.shape}")
        return flagged
    if flagged.size and (flagged.min() < 0 or flagged.max() >= n):
        raise ValueError(f"flagged indices must be in [0, {n})")
    if np.unique(flagged).size != flagged.size:
        raise ValueError("flagged indices contain duplicates")
    mask = np.zeros(n, dtype=bool)
    mask[flagged.astype(np.int64)] = True
    return mask


def detection_prf(flagged: np.ndarray, error_mask: np.ndarray) -> dict[str, float]:
    """Precision, recall and F1 of ``flagged`` against ``error_mask``.

    Args:
        flagged: indices of flagged examples, or a boolean mask of shape (n,).
        error_mask: (n,) bool, True where the label is actually wrong.

    Returns:
        dict with ``precision``, ``recall``, ``f1`` (floats, possibly nan) and
        the counts ``tp``, ``n_flagged``, ``n_errors``.
    """
    error_mask = np.asarray(error_mask, dtype=bool)
    flags = as_flag_mask(flagged, error_mask.size)
    tp = int((flags & error_mask).sum())
    n_flagged, n_errors = int(flags.sum()), int(error_mask.sum())

    precision = tp / n_flagged if n_flagged else float("nan")
    recall = tp / n_errors if n_errors else float("nan")
    if np.isnan(precision) or np.isnan(recall):
        f1 = float("nan")
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "n_flagged": n_flagged,
        "n_errors": n_errors,
    }


def self_confidence(labels: np.ndarray, pred_probs: np.ndarray) -> np.ndarray:
    """``pred_probs[i, labels[i]]``: the model's probability for the given label."""
    labels = np.asarray(labels, dtype=np.int64)
    pred_probs = np.asarray(pred_probs)
    if pred_probs.ndim != 2 or pred_probs.shape[0] != labels.shape[0]:
        raise ValueError(f"shape mismatch: labels {labels.shape}, pred_probs {pred_probs.shape}")
    return pred_probs[np.arange(labels.size), labels]


def rank_by_self_confidence(labels: np.ndarray, pred_probs: np.ndarray) -> np.ndarray:
    """Indices ordered from least to most self-confident (most suspicious first).

    Ties are broken by index (stable sort), so the ranking is deterministic.
    """
    return np.argsort(self_confidence(labels, pred_probs), kind="stable")


def flag_lowest_self_confidence(
    labels: np.ndarray, pred_probs: np.ndarray, n_flag: int
) -> np.ndarray:
    """Baseline detector: flag the ``n_flag`` least self-confident examples."""
    if not 0 <= n_flag <= len(labels):
        raise ValueError(f"n_flag must be in [0, {len(labels)}], got {n_flag}")
    return rank_by_self_confidence(labels, pred_probs)[:n_flag]
