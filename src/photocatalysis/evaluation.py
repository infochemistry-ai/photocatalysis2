"""Evaluation protocol: repeated K-fold, group-aware CV and hold-out metrics."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RepeatedKFold, cross_validate

from photocatalysis.config import RANDOM_STATE


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
    }


def evaluate(estimator, X, y, groups) -> dict[str, float]:
    """5x5 repeated K-fold (seed 42) plus GroupKFold over source studies."""
    scoring = {"r2": "r2", "mae": "neg_mean_absolute_error"}
    repeated = cross_validate(
        estimator,
        X,
        y,
        cv=RepeatedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE),
        scoring=scoring,
        n_jobs=-1,
    )
    grouped = cross_validate(
        estimator,
        X,
        y,
        cv=GroupKFold(n_splits=5),
        groups=groups,
        scoring=scoring,
        n_jobs=-1,
    )
    return {
        "R2 (5x5 CV)": repeated["test_r2"].mean(),
        "R2 std": repeated["test_r2"].std(),
        "MAE (5x5 CV)": -repeated["test_mae"].mean(),
        "R2 (GroupKFold)": grouped["test_r2"].mean(),
        "MAE (GroupKFold)": -grouped["test_mae"].mean(),
    }
