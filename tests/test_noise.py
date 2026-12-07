"""Tests for synthetic label-noise injection."""

import numpy as np
import pytest

from lq.noise import (
    class_conditional_noise_matrix,
    inject_noise,
    make_noise_matrix,
    uniform_noise_matrix,
    validate_noise_matrix,
)

K, SEED = 10, 0
RATES = [0.0, 0.1, 0.2, 0.4]


@pytest.fixture
def labels():
    # imbalanced classes, so per-class rounding differs between classes
    rng = np.random.default_rng(SEED)
    sizes = rng.integers(300, 1200, size=K)
    return rng.permutation(np.repeat(np.arange(K), sizes))


def matrices(rate):
    return {
        kind: make_noise_matrix(kind, K, rate, seed=SEED)
        for kind in ("uniform", "class_conditional")
    }


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("kind", ["uniform", "class_conditional"])
def test_realized_rates_match_requested(labels, rate, kind):
    T = matrices(rate)[kind]
    noisy, mask = inject_noise(labels, T, seed=SEED)
    sizes = np.bincount(labels, minlength=K)
    # each transition count is off by < 1 from its expectation (rounding only)
    counts = np.zeros((K, K))
    np.add.at(counts, (noisy, labels), 1)
    assert np.abs(counts - T * sizes).max() < 1.0
    # per-class flip rate within 1/n_j; overall within 1/min(n_j)
    per_class = np.array([mask[labels == j].mean() for j in range(K)])
    assert (np.abs(per_class - rate) <= 1.0 / sizes).all()
    assert abs(mask.mean() - rate) <= 1.0 / sizes.min()


@pytest.mark.parametrize("kind", ["uniform", "class_conditional"])
def test_error_mask_is_exactly_the_flipped_rows(labels, kind):
    noisy, mask = inject_noise(labels, matrices(0.2)[kind], seed=SEED)
    np.testing.assert_array_equal(mask, noisy != labels)
    assert mask.dtype == bool


@pytest.mark.parametrize("kind", ["uniform", "class_conditional"])
def test_deterministic_under_seed(labels, kind):
    T = matrices(0.2)[kind]
    a, b = inject_noise(labels, T, seed=1), inject_noise(labels, T, seed=1)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    c = inject_noise(labels, T, seed=2)
    assert not np.array_equal(a[0], c[0])
    np.testing.assert_array_equal(
        class_conditional_noise_matrix(K, 0.2, seed=3),
        class_conditional_noise_matrix(K, 0.2, seed=3),
    )


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("kind", ["uniform", "class_conditional"])
def test_number_of_classes_unchanged(labels, rate, kind):
    noisy, _ = inject_noise(labels, matrices(rate)[kind], seed=SEED)
    assert noisy.shape == labels.shape and noisy.dtype == np.int64
    assert noisy.min() >= 0 and noisy.max() < K
    np.testing.assert_array_equal(np.unique(noisy), np.unique(labels))


def test_input_labels_not_modified(labels):
    before = labels.copy()
    inject_noise(labels, uniform_noise_matrix(K, 0.4), seed=SEED)
    np.testing.assert_array_equal(labels, before)


def test_k2():
    y = np.repeat([0, 1], [500, 300])
    noisy, mask = inject_noise(y, uniform_noise_matrix(2, 0.1), seed=SEED)
    assert mask[y == 0].sum() == 50 and mask[y == 1].sum() == 30
    np.testing.assert_array_equal(noisy[mask], 1 - y[mask])


def test_matrices_are_column_stochastic():
    for rate in RATES:
        for T in matrices(rate).values():
            validate_noise_matrix(T)
            np.testing.assert_allclose(np.diag(T), 1 - rate)


@pytest.mark.parametrize(
    "T",
    [
        np.array([[0.9, 0.2], [0.2, 0.8]]),  # columns don't sum to 1
        np.array([[1.1, 0.0], [-0.1, 1.0]]),  # negative entry
        np.array([[0.0, 0.5], [1.0, 0.5]]),  # zero diagonal: class 0 would vanish
        np.ones((1, 1)),  # k < 2
    ],
)
def test_invalid_matrix_raises(T):
    with pytest.raises(ValueError):
        inject_noise(np.array([0, 0, 0]), T, seed=SEED)


def test_noise_kind():
    np.testing.assert_array_equal(
        make_noise_matrix("uniform", K, 0.2, seed=SEED), uniform_noise_matrix(K, 0.2)
    )
    np.testing.assert_array_equal(
        make_noise_matrix("class_conditional", K, 0.2, seed=SEED),
        class_conditional_noise_matrix(K, 0.2, seed=SEED),
    )
    with pytest.raises(ValueError, match="unknown noise kind"):
        make_noise_matrix("pairflip", K, 0.2, seed=SEED)


def test_bad_rate_or_labels_raise():
    with pytest.raises(ValueError):
        uniform_noise_matrix(K, 1.0)
    with pytest.raises(ValueError):
        inject_noise(np.array([0, K]), uniform_noise_matrix(K, 0.1), seed=SEED)
