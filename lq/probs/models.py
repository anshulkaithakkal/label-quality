"""Classifiers for the k-fold pred_probs harness."""

from __future__ import annotations

from collections.abc import Sequence

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def tuned_logreg(
    Cs: Sequence[float],
    inner_splits: int = 3,
    seed: int = 0,
    max_iter: int = 1000,
    n_jobs: int | None = None,
) -> GridSearchCV:
    """StandardScaler + LogisticRegression with C chosen by inner CV.

    Used as the estimator inside ``cross_val_pred_probs``: it is cloned and fit
    once per outer training fold, so the C search only ever sees that fold's
    training rows and their *noisy* labels. Selection is by log-loss, since CL
    consumes probabilities, and the scaler is refit inside every inner split.
    """
    pipe = Pipeline(
        [
            ("scale", StandardScaler()),
            ("logreg", LogisticRegression(max_iter=max_iter)),
        ]
    )
    return GridSearchCV(
        pipe,
        param_grid={"logreg__C": list(Cs)},
        scoring="neg_log_loss",
        cv=StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed),
        refit=True,
        n_jobs=n_jobs,
    )
