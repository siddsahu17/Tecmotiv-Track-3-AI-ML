"""Model wrappers with one interface: fit(X, y) and predict_proba(X) -> P(failed) as a 1-D array.

X is always the output of src.features.build_features (categoricals as pandas Categorical).
"""
from __future__ import annotations

from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL, N_THREADS, SEED


class PriorModel:
    """Predicts the training failure rate for every job (AUC 0.5 by construction)."""

    name = "prior_rate"

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "PriorModel":
        self.rate_ = float(np.mean(y))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.rate_)


class LogisticModel:
    """One-hot categoricals + median-imputed, standardised numerics (incl. the EDA threshold flags)."""

    name = "logistic_regression"

    def __init__(self, C: float = 1.0):
        self.C = C

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LogisticModel":
        num = [c for c in X.columns if c not in CATEGORICAL]
        cats = [list(X[c].cat.categories) for c in CATEGORICAL]
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(categories=cats, handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ])
        self.pipe_ = Pipeline([("pre", pre), ("lr", LogisticRegression(C=self.C, max_iter=5000))])
        self.pipe_.fit(self._prep(X), y)
        return self

    @staticmethod
    def _prep(X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for c in CATEGORICAL:
            out[c] = out[c].astype(str)
        return out

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipe_.predict_proba(self._prep(X))[:, 1]


LGBM_FIXED = dict(objective="binary", random_state=SEED, n_jobs=N_THREADS, deterministic=True,
                  force_row_wise=True, verbose=-1, subsample_freq=1)


class LGBMModel:
    """LightGBM on the native categorical columns. n_estimators comes from early stopping during tuning."""

    name = "lightgbm"

    def __init__(self, params: dict[str, Any] | None = None, extra_categorical: list[str] | None = None):
        self.params = params or {}
        self.extra_categorical = extra_categorical or []

    def fit(self, X: pd.DataFrame, y: np.ndarray, eval_set: tuple[pd.DataFrame, np.ndarray] | None = None,
            early_stopping_rounds: int | None = None) -> "LGBMModel":
        self.model_ = lgb.LGBMClassifier(**{**LGBM_FIXED, **self.params})
        kw: dict[str, Any] = {}
        if eval_set is not None:
            kw["eval_X"], kw["eval_y"] = (eval_set[0],), (eval_set[1],)
            kw["eval_metric"] = "binary_logloss"
            kw["callbacks"] = [lgb.early_stopping(early_stopping_rounds, verbose=False)] if early_stopping_rounds else []
        self.model_.fit(X, y, **kw)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X)[:, 1]

    def raw_contributions(self, X: pd.DataFrame) -> np.ndarray:
        """SHAP values in log-odds space (last column = bias), straight from LightGBM."""
        return self.model_.predict_proba(X, pred_contrib=True)


class EBMModel:
    """Explainable Boosting Machine (interpret): additive per-feature shape functions + a few pairwise terms."""

    name = "ebm"

    def __init__(self, **params: Any):
        self.params = params

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "EBMModel":
        from interpret.glassbox import ExplainableBoostingClassifier

        self.model_ = ExplainableBoostingClassifier(random_state=SEED, n_jobs=N_THREADS, **self.params)
        # Threads, not joblib's default loky process pool: on Windows the process pool intermittently deadlocked
        # (main process spinning, workers idle). EBM boosting runs in native code that releases the GIL, so threads
        # are faster here and give bit-identical predictions (checked: max difference 0.0).
        with joblib.parallel_config(backend="threading"):
            self.model_.fit(self._prep(X), y)
        return self

    @staticmethod
    def _prep(X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for c in CATEGORICAL:
            out[c] = out[c].astype(str)
        return out

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(self._prep(X))[:, 1]
