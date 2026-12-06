"""Out-of-sample predicted probabilities via stratified k-fold cross-validation.

Every row of the returned ``pred_probs`` comes from a model that never saw that
row during fitting. Confident Learning needs this: in-sample probabilities just
echo the (noisy) labels back and every example looks clean.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import StratifiedKFold


def make_folds(labels: np.ndarray, n_splits: int, seed: int) -> np.ndarray:
    """Assign each example to one held-out fold, stratified on ``labels``.

    Returns ``fold_ids`` with shape (n,), values in ``[0, n_splits)``.
    """
    labels = np.asarray(labels)
    fold_ids = np.full(len(labels), -1, dtype=np.int64)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (_, test_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        fold_ids[test_idx] = fold
    assert (fold_ids >= 0).all()
    return fold_ids


def cross_val_pred_probs(
    X: np.ndarray,
    labels: np.ndarray,
    estimator: BaseEstimator,
    n_splits: int = 5,
    seed: int = 0,
    n_classes: int | None = None,
    return_models: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, list[BaseEstimator]]:
    """Fit ``estimator`` on k-1 folds and predict the held-out fold, k times.

    Args:
        X: features, shape (n, d).
        labels: (noisy) integer labels in ``[0, k)``, shape (n,).
        estimator: any sklearn classifier with ``predict_proba``. It is cloned
            per fold, so anything fit inside it (e.g. a scaler in a Pipeline)
            only ever sees that fold's training rows.
        n_splits: number of folds.
        seed: controls the fold assignment.
        n_classes: k. Defaults to ``labels.max() + 1``.
        return_models: also return the fitted model of each fold (fold i's
            model was trained on rows with ``fold_ids != i``), e.g. to record
            hyperparameters chosen by an inner search.

    Returns:
        ``(pred_probs, fold_ids)``: shapes (n, k) and (n,), plus the list of
        fitted models if ``return_models``.
    """
    X = np.asarray(X)
    labels = np.asarray(labels)
    if len(X) != len(labels):
        raise ValueError(f"X has {len(X)} rows but labels has {len(labels)}")
    k = int(labels.max()) + 1 if n_classes is None else n_classes

    fold_ids = make_folds(labels, n_splits, seed)
    pred_probs = np.full((len(labels), k), np.nan)
    models = []

    for fold in range(n_splits):
        train = fold_ids != fold
        test = ~train
        model = clone(estimator)
        model.fit(X[train], labels[train])
        probs = model.predict_proba(X[test])
        # Map the model's columns onto all k classes (a class can be absent from
        # a training split when it is very rare); absent classes get prob 0.
        classes = _final_classes(model)
        pred_probs[np.ix_(test, classes)] = probs
        pred_probs[np.ix_(test, np.setdiff1d(np.arange(k), classes))] = 0.0
        models.append(model)

    assert not np.isnan(pred_probs).any()
    if return_models:
        return pred_probs, fold_ids, models
    return pred_probs, fold_ids


def _final_classes(model: BaseEstimator) -> np.ndarray:
    classes = getattr(model, "classes_", None)
    if classes is None:  # a Pipeline exposes classes_ via its last step
        classes = model[-1].classes_
    return np.asarray(classes, dtype=np.int64)
