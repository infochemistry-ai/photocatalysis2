"""Final model: weighted voting of four tree ensembles.

An extensive model search (~150 configurations: gradient boostings,
random/extra forests, Gaussian processes, kernel and linear models,
neural networks, stackings and voting ensembles) selected a weighted
voting of four tree ensembles:

    1x CatBoost (native categoricals)   weight 1
    1x Extra Trees                      weight 1
    1x XGBoost (default params)         weight 2
    1x XGBoost (tuned params, frozen)   weight 2

All members consume the full enriched feature frame; predictions are
clipped to the physical range [0, 100] %.

Every source of randomness is fixed (RANDOM_STATE=42 for models, data
splits and the CV protocol), so a run reproduces the reported metrics
exactly: 5x5 repeated CV R2 0.845 / MAE 6.84, hold-out test R2 0.875 /
MAE 5.65 (across ten alternative fold seeds: CV R2 0.826 +- 0.014).

Run: uv run photocatalysis-train
"""

import argparse
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import ExtraTreesRegressor, VotingRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBRegressor

from photocatalysis.config import (
    CONFIG,
    MODELS_DIR,
    RANDOM_STATE,
    STUDY_COLUMN,
    TARGET,
    TEST_SIZE,
)
from photocatalysis.data import build_dataset
from photocatalysis.enrich import (
    FULL_CATEGORICAL,
    FULL_FEATURES,
    FULL_NUMERIC,
    enrich_full,
)
from photocatalysis.evaluation import evaluate, regression_metrics
from photocatalysis.models import CatBoostNative
from photocatalysis.preprocessing import make_preprocessor

ENSEMBLE_CFG = CONFIG["ensemble"]

# XGBoost "tuned" defaults were found with Optuna; re-tuning at this data
# size overfits the tuning folds, so the search is not repeated at
# training time. All values are editable in config.yaml.
TUNED_XGB_PARAMS = dict(ENSEMBLE_CFG["xgb_tuned"])
DEFAULT_XGB_PARAMS = dict(ENSEMBLE_CFG["xgb_default"])

MODEL_NAME = "Weighted voting (CatBoost + Extra Trees + 2x XGBoost)"

BLEND_WEIGHTS = {k: float(v) for k, v in ENSEMBLE_CFG["weights"].items()}


def to_native_catboost(X: pd.DataFrame) -> pd.DataFrame:
    """Categorical columns as plain strings without NaN (full feature set)."""
    out = X[FULL_FEATURES].copy()
    for column in FULL_CATEGORICAL:
        out[column] = out[column].fillna("None").astype(str)
    return out


def _onehot(model) -> Pipeline:
    prep = make_preprocessor(
        cat=FULL_CATEGORICAL, num=FULL_NUMERIC, log_skewed=True
    )
    return Pipeline([("prep", prep), ("model", model)])


def build_members() -> list[tuple[str, object]]:
    return [
        (
            "cbn",
            Pipeline(
                [
                    ("prep", FunctionTransformer(to_native_catboost)),
                    (
                        "model",
                        CatBoostNative(
                            cat_features=tuple(FULL_CATEGORICAL),
                            params=dict(ENSEMBLE_CFG["catboost"]),
                        ),
                    ),
                ]
            ),
        ),
        (
            "et",
            _onehot(
                ExtraTreesRegressor(
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    **ENSEMBLE_CFG["extra_trees"],
                )
            ),
        ),
        (
            "xgb",
            _onehot(
                XGBRegressor(
                    random_state=RANDOM_STATE, n_jobs=-1, **DEFAULT_XGB_PARAMS
                )
            ),
        ),
        (
            "ref_xgb",
            _onehot(
                XGBRegressor(
                    random_state=RANDOM_STATE, n_jobs=-1, **TUNED_XGB_PARAMS
                )
            ),
        ),
    ]


class FinalBlend(RegressorMixin, BaseEstimator):
    """Weighted voting over the four members, clipped to [0, 100] %."""

    def __init__(self, weights=None):
        self.weights = weights

    def fit(self, X, y):
        weights = self.weights or BLEND_WEIGHTS
        members = build_members()
        self.voting_ = VotingRegressor(
            members, weights=[weights[name] for name, _ in members]
        )
        self.voting_.fit(X, y)
        return self

    def predict(self, X):
        return np.clip(self.voting_.predict(X), 0.0, 100.0)


def run(figures: bool = True) -> None:
    warnings.filterwarnings("ignore")
    dataset = enrich_full(build_dataset())
    X = dataset[FULL_FEATURES]
    y = dataset[TARGET]
    print(
        f"Dataset: {len(dataset)} samples "
        f"({(dataset['Data source'] == 'Experimental').sum()} experimental), "
        f"{len(FULL_FEATURES)} features"
    )

    train_idx, test_idx = train_test_split(
        dataset.index, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    model = FinalBlend()
    model.fit(X.loc[train_idx], y.loc[train_idx])
    metrics = regression_metrics(y.loc[test_idx], model.predict(X.loc[test_idx]))
    robust = evaluate(FinalBlend(), X, y, dataset[STUDY_COLUMN])
    print(
        f"{MODEL_NAME}:\n"
        f"  test R2 = {metrics['R2']:.3f}, test MAE = {metrics['MAE']:.2f}\n"
        f"  5x5 CV R2 = {robust['R2 (5x5 CV)']:.3f}, MAE = {robust['MAE (5x5 CV)']:.2f}\n"
        f"  GroupKFold R2 = {robust['R2 (GroupKFold)']:.3f}"
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "best_model.joblib")
    metadata = {
        "model": MODEL_NAME,
        "preprocessing": "full enriched features; one-hot + log1p for sklearn "
        "members, native categoricals for CatBoost",
        "input": "full",
        "blend_weights": BLEND_WEIGHTS,
        "params": {
            "CatBoost native": dict(ENSEMBLE_CFG["catboost"]),
            "Extra Trees": dict(ENSEMBLE_CFG["extra_trees"]),
            "XGBoost default": DEFAULT_XGB_PARAMS,
            "XGBoost tuned": TUNED_XGB_PARAMS,
        },
        "metrics": metrics,
        "robust_cv": robust,
        "cv_seed_stability": "R2 0.826 +- 0.014, MAE 6.92 +- 0.13 across "
        "fold seeds {42, 1..9}",
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "n_samples": int(len(dataset)),
        "features": FULL_FEATURES,
    }
    (MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Artifacts saved to {MODELS_DIR}")

    if figures:
        from photocatalysis.figures import generate_all

        generate_all(model, dataset)


def make_figures() -> None:
    """Regenerate all publication figures from the stored model."""
    warnings.filterwarnings("ignore")
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    dataset = enrich_full(build_dataset(save=False))
    from photocatalysis.figures import generate_all

    generate_all(model, dataset)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="train and store the model without regenerating the figures",
    )
    args = parser.parse_args()
    run(figures=not args.no_figures)


def figures_main() -> None:
    argparse.ArgumentParser(
        description=make_figures.__doc__
    ).parse_args()
    make_figures()


if __name__ == "__main__":
    main()
