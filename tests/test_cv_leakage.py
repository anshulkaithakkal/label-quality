"""Tests that cross-validated pred_probs are truly out-of-sample."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lq.probs.cv import cross_val_pred_probs, make_folds
from lq.probs.models import tuned_logreg

N, D, K, SPLITS, SEED = 2000, 16, 10, 5, 0


@pytest.fixture
def random_data():
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(N, D))
    labels = rng.integers(0, K, size=N)  # pure noise: no signal to learn
    return X, labels


def test_fold_membership(random_data):
    """(a) Each row is held out exactly once; never in its fold's training set."""
    _, labels = random_data
    fold_ids = make_folds(labels, SPLITS, SEED)
    assert fold_ids.shape == (N,)
    assert set(np.unique(fold_ids)) == set(range(SPLITS))
    for fold in range(SPLITS):
        held_out = np.flatnonzero(fold_ids == fold)
        train = np.flatnonzero(fold_ids != fold)
        assert np.intersect1d(held_out, train).size == 0
        assert held_out.size + train.size == N


# Chance accuracy is 1/K = 0.10; its std at N=2000 is sqrt(.1*.9/2000) ~ 0.007.
# A leaked 1-NN memorises every row, so accuracy would be ~1.0.
CHANCE_TOLERANCE = 0.05


def test_random_labels_1nn_is_near_chance(random_data):
    """(b) Behavioural check: 1-NN on random labels must not beat chance OOS."""
    X, labels = random_data
    pred_probs, _ = cross_val_pred_probs(
        X, labels, KNeighborsClassifier(n_neighbors=1), n_splits=SPLITS, seed=SEED
    )
    acc = (pred_probs.argmax(1) == labels).mean()
    assert abs(acc - 1 / K) < CHANCE_TOLERANCE, acc


def test_leakage_detector_fires_on_in_sample_probs(random_data):
    """Positive control: the same check catches in-sample predictions."""
    X, labels = random_data
    leaky = KNeighborsClassifier(n_neighbors=1).fit(X, labels)
    acc = (leaky.predict_proba(X).argmax(1) == labels).mean()
    assert abs(acc - 1 / K) >= CHANCE_TOLERANCE, acc


def test_pred_probs_shape_and_simplex(random_data):
    """(c) Shape (n, k), rows sum to 1, values in [0, 1]."""
    X, labels = random_data
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    pred_probs, _ = cross_val_pred_probs(X, labels, model, n_splits=SPLITS, seed=SEED)
    assert pred_probs.shape == (N, K)
    np.testing.assert_allclose(pred_probs.sum(1), 1.0, atol=1e-6)
    assert (pred_probs >= 0).all() and (pred_probs <= 1).all()


def test_deterministic_under_seed(random_data):
    """(d) Same seed -> identical pred_probs and fold_ids."""
    X, labels = random_data
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    a = cross_val_pred_probs(X, labels, model, n_splits=SPLITS, seed=SEED)
    b = cross_val_pred_probs(X, labels, model, n_splits=SPLITS, seed=SEED)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_tuned_logreg_sees_only_outer_training_rows(random_data):
    """The inner C search and the scaler are fit per outer fold, on its training rows only."""
    X, labels = random_data
    Cs = [0.01, 0.1]
    model = tuned_logreg(Cs, inner_splits=3, seed=SEED, max_iter=500)
    pred_probs, fold_ids, models = cross_val_pred_probs(
        X, labels, model, n_splits=SPLITS, seed=SEED, return_models=True
    )
    assert len(models) == SPLITS
    for fold, m in enumerate(models):
        n_train = int((fold_ids != fold).sum())
        assert m.best_estimator_.named_steps["scale"].n_samples_seen_ == n_train
        assert m.best_params_["logreg__C"] in Cs
    np.testing.assert_allclose(pred_probs.sum(1), 1.0, atol=1e-6)


def test_missing_class_in_train_split_gets_zero_prob():
    """A class too rare to appear in some training split still gets a column."""
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(100, 4))
    labels = np.r_[np.zeros(50, int), np.ones(49, int), [2]]  # class 2 has 1 example
    with pytest.warns(UserWarning):  # sklearn warns: class 2 has < n_splits members
        pred_probs, _ = cross_val_pred_probs(
            X, labels, LogisticRegression(), n_splits=5, seed=SEED, n_classes=3
        )
    assert pred_probs.shape == (100, 3)
    assert pred_probs[99, 2] == 0.0  # held out, so its model never saw class 2
    np.testing.assert_allclose(pred_probs.sum(1), 1.0, atol=1e-6)
