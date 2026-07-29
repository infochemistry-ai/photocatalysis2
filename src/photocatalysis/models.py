"""Model wrappers."""

from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, RegressorMixin

from photocatalysis.config import RANDOM_STATE


class CatBoostNative(RegressorMixin, BaseEstimator):
    """sklearn-clonable CatBoost with native categorical features.

    CatBoostRegressor mutates ``cat_features`` in get_params, which breaks
    sklearn ``clone`` (and with it cross-validation); this wrapper stores
    the constructor arguments untouched.
    """

    def __init__(self, cat_features=(), params=None):
        self.cat_features = cat_features
        self.params = params

    def fit(self, X, y, sample_weight=None):
        self.model_ = CatBoostRegressor(
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
            cat_features=list(self.cat_features),
            **(self.params or {}),
        )
        self.model_.fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.model_.predict(X)
