"""Feature preprocessing for the ensemble members."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SKEWED_FEATURES = ["Additive content [wt%]", "SBET [m^2/g]"]


def make_preprocessor(
    cat: list[str],
    num: list[str],
    log_skewed: bool = True,
    scale: bool = False,
) -> ColumnTransformer:
    """One-hot categoricals + median-imputed numerics.

    Skewed numeric features (surface area, additive content) are optionally
    log1p-transformed; ``scale`` standardizes numerics for scale-sensitive
    models. Imputation lives inside the pipeline so cross-validation folds
    never leak statistics.
    """

    def numeric_steps(log: bool) -> Pipeline:
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if log:
            steps.append(
                ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))
            )
        if scale:
            steps.append(("scaler", StandardScaler()))
        return Pipeline(steps)

    skewed = [f for f in num if log_skewed and f in SKEWED_FEATURES]
    plain = [f for f in num if f not in skewed]
    transformers = [
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ("num", numeric_steps(log=False), plain),
    ]
    if skewed:
        transformers.append(("num_log", numeric_steps(log=True), skewed))
    return ColumnTransformer(transformers)
