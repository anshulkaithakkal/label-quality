"""Synthetic label-noise injection with a known ground-truth error mask.

Convention (same as cleanlab's ``noise_matrix``):
    ``noise_matrix[i, j] = P(noisy_label = i | true_label = j)``,
so every column sums to 1 and the diagonal holds the per-class keep rates.

``inject_noise`` is *exact*: for each true class ``j`` with ``n_j`` examples it
flips exactly ``round(noise_matrix[i, j] * n_j)`` of them to class ``i``
(largest-remainder rounding, so each class's counts add up to ``n_j``). Which
examples get flipped is chosen uniformly at random with the given seed.
Realized rates therefore match the requested ones up to 1/n_j rounding.
"""

from __future__ import annotations

import numpy as np


def uniform_noise_matrix(k: int, rate: float) -> np.ndarray:
    """Every class keeps ``1 - rate``; the flipped mass is spread evenly."""
    _check_rate(k, rate)
    T = np.full((k, k), rate / (k - 1))
    np.fill_diagonal(T, 1.0 - rate)
    return T


def class_conditional_noise_matrix(
    k: int, rate: float, seed: int, concentration: float = 1.0
) -> np.ndarray:
    """Every class keeps ``1 - rate``; its flipped mass goes to the other
    classes in proportions drawn from ``Dirichlet(concentration)``.

    So the overall noise rate is ``rate`` whatever the class priors, but *where*
    each class's errors go depends on the class (smaller ``concentration`` =
    more concentrated, closer to pair-flipping).
    """
    _check_rate(k, rate)
    rng = np.random.default_rng(seed)
    T = np.zeros((k, k))
    for j in range(k):
        others = np.delete(np.arange(k), j)
        T[others, j] = rate * rng.dirichlet(np.full(k - 1, concentration))
        T[j, j] = 1.0 - rate
    return T


def make_noise_matrix(kind: str, k: int, rate: float, seed: int) -> np.ndarray:
    """The noise matrix for ``kind``: "uniform" (which ignores ``seed``) or "class_conditional"."""
    if kind == "uniform":
        return uniform_noise_matrix(k, rate)
    if kind == "class_conditional":
        return class_conditional_noise_matrix(k, rate, seed=seed)
    raise ValueError(f"unknown noise kind {kind!r}")


def inject_noise(
    labels: np.ndarray, noise_matrix: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Flip ``labels`` according to ``noise_matrix``.

    Args:
        labels: true labels in ``[0, k)``, shape (n,).
        noise_matrix: (k, k), ``[i, j] = P(noisy = i | true = j)``.
        seed: controls which examples are flipped.

    Returns:
        ``(noisy_labels, error_mask)``; ``error_mask[i]`` is True iff
        ``noisy_labels[i] != labels[i]``.
    """
    labels = np.asarray(labels, dtype=np.int64)
    T = np.asarray(noise_matrix, dtype=float)
    validate_noise_matrix(T)
    k = T.shape[0]
    if labels.min() < 0 or labels.max() >= k:
        raise ValueError(f"labels must be in [0, {k}), got [{labels.min()}, {labels.max()}]")

    rng = np.random.default_rng(seed)
    noisy = labels.copy()
    for j in range(k):
        idx = np.flatnonzero(labels == j)
        if idx.size == 0:
            continue
        counts = _largest_remainder(T[:, j] * idx.size)
        idx = rng.permutation(idx)
        noisy[idx] = np.repeat(np.arange(k), counts)
    return noisy, noisy != labels


def validate_noise_matrix(T: np.ndarray, atol: float = 1e-9) -> None:
    """Raise unless T is a (k, k) column-stochastic matrix with a positive diagonal.

    A positive diagonal guarantees every class keeps some of its own examples.
    """
    if T.ndim != 2 or T.shape[0] != T.shape[1] or T.shape[0] < 2:
        raise ValueError(f"noise_matrix must be (k, k) with k >= 2, got {T.shape}")
    if (T < -atol).any():
        raise ValueError("noise_matrix has negative entries")
    if not np.allclose(T.sum(axis=0), 1.0, atol=atol):
        raise ValueError(f"noise_matrix columns must sum to 1, got {T.sum(axis=0)}")
    if (np.diag(T) <= 0).any():
        raise ValueError("noise_matrix diagonal must be > 0 (a class would vanish)")


def _largest_remainder(expected: np.ndarray) -> np.ndarray:
    """Round non-negative reals to integers that keep their (integer) sum."""
    total = int(round(expected.sum()))
    floor = np.floor(expected).astype(np.int64)
    short = total - floor.sum()
    # stable sort: ties broken by class index, so the result is deterministic
    order = np.argsort(-(expected - floor), kind="stable")
    floor[order[:short]] += 1
    return floor


def _check_rate(k: int, rate: float) -> None:
    if k < 2:
        raise ValueError(f"need k >= 2 classes, got {k}")
    if not 0.0 <= rate < 1.0:
        raise ValueError(f"rate must be in [0, 1), got {rate}")
