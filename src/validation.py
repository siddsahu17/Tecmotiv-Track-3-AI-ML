"""Requirement 2: validation schemes that match reality, all scored through metrics.evaluate().

1. time    : train Jan-Apr, calibrate May, test June (primary; matches "later dates").
2. tenant  : GroupKFold(5) on tenant_id (tenant is NOT a feature) -> every test tenant is unseen.
3. random  : stratified 80/20 (for contrast only: mixes months and tenants between train and test).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, train_test_split

from src.config import (
    CALIB_END,
    DATA_PATH,
    N_TENANT_FOLDS,
    RANDOM_TEST_SIZE,
    SEED,
    TARGET,
    TENANT_COL,
    TRAIN_END,
    TS_COL,
)
from src.features import build_features, fit_categories
from src.metrics import evaluate, policy_costs

SCHEMES = ["time", "tenant", "random"]


@dataclass
class Fold:
    name: str
    train: np.ndarray  # positional indices into the full frame
    test: np.ndarray
    calib: np.ndarray | None = None


@dataclass
class SchemeResult:
    scheme: str
    model: str
    metrics: dict[str, Any]
    fold_metrics: list[dict[str, Any]] = field(default_factory=list)
    y: np.ndarray | None = None
    p: np.ndarray | None = None
    decision: np.ndarray | None = None
    test_index: np.ndarray | None = None


def load_train(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["_ts"] = pd.to_datetime(df[TS_COL])  # split helper only, never a feature
    return df


def time_folds(df: pd.DataFrame) -> list[Fold]:
    ts = df["_ts"]
    train = np.flatnonzero(ts < TRAIN_END)
    calib = np.flatnonzero((ts >= TRAIN_END) & (ts < CALIB_END))
    test = np.flatnonzero(ts >= CALIB_END)
    return [Fold("time", train, test, calib)]


def tenant_folds(df: pd.DataFrame) -> list[Fold]:
    gkf = GroupKFold(n_splits=N_TENANT_FOLDS)
    return [Fold(f"tenant_fold{i}", tr, te) for i, (tr, te) in enumerate(gkf.split(df, groups=df[TENANT_COL]))]


def random_folds(df: pd.DataFrame) -> list[Fold]:
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=RANDOM_TEST_SIZE, stratify=df[TARGET], random_state=SEED)
    return [Fold("random", np.sort(tr), np.sort(te))]


FOLD_MAKERS: dict[str, Callable[[pd.DataFrame], list[Fold]]] = {
    "time": time_folds, "tenant": tenant_folds, "random": random_folds,
}

# decision_fn(df_train, df_test, p) -> decisions in {1, 0, -1}; None = threshold rule only
DecisionFn = Callable[[pd.DataFrame, pd.DataFrame, np.ndarray], np.ndarray]


def run_scheme(df: pd.DataFrame, scheme: str, make_model: Callable[[], Any], model_name: str,
               make_calibrator: Callable[[], Any] | None = None, decision_fn: DecisionFn | None = None,
               X_extra: Callable[[pd.DataFrame], pd.DataFrame] | None = None) -> SchemeResult:
    """Fit a fresh model per fold (categories learned from that fold's training rows), score its test rows.

    make_calibrator: if given and the fold has a calibration slice (time split), fit it on the model's
    predictions for that slice and apply it to the test predictions.
    X_extra: optional extra columns appended to the features (used only for the tenant-memorisation experiment).
    """
    y_all, p_all, d_all, idx_all, fold_metrics = [], [], [], [], []
    y = df[TARGET].to_numpy()
    for fold in FOLD_MAKERS[scheme](df):
        cats = fit_categories(df.iloc[fold.train])
        X = build_features(df, cats)
        if X_extra is not None:
            X = pd.concat([X, X_extra(df)], axis=1)
        model = make_model().fit(X.iloc[fold.train], y[fold.train])
        p = model.predict_proba(X.iloc[fold.test])
        if make_calibrator is not None and fold.calib is not None:
            cal = make_calibrator().fit(model.predict_proba(X.iloc[fold.calib]), y[fold.calib])
            p = cal.predict(p)
        d = decision_fn(df.iloc[fold.train], df.iloc[fold.test], p) if decision_fn else None
        fold_metrics.append({"fold": fold.name, **evaluate(y[fold.test], p, d)})
        y_all.append(y[fold.test])
        p_all.append(p)
        idx_all.append(fold.test)
        if d is not None:
            d_all.append(d)
    yv, pv = np.concatenate(y_all), np.concatenate(p_all)
    dv = np.concatenate(d_all) if decision_fn else None
    metrics = evaluate(yv, pv, dv)
    metrics.update({f"policy_{k}": v for k, v in policy_costs(yv).items()})
    if len(fold_metrics) > 1:
        for k in ("auc", "pr_auc", "cost_per_job", "brier"):
            vals = [m[k] for m in fold_metrics]
            metrics[f"{k}_fold_mean"], metrics[f"{k}_fold_std"] = float(np.mean(vals)), float(np.std(vals))
        # Ranking metrics are not comparable across folds (each fold has its own model), so pooled AUC is biased
        # (a constant predictor scores != 0.5). Report the fold mean as AUC / PR-AUC; costs and Brier stay pooled.
        metrics["auc_pooled"], metrics["pr_auc_pooled"] = metrics["auc"], metrics["pr_auc"]
        metrics["auc"], metrics["pr_auc"] = metrics["auc_fold_mean"], metrics["pr_auc_fold_mean"]
    return SchemeResult(scheme, model_name, metrics, fold_metrics, yv, pv, dv, np.concatenate(idx_all))


def main() -> None:
    from src.models import PriorModel

    df = load_train()
    print("| Scheme | Model | n test | AUC | Brier | ECE | LogLoss | Cost/job | Alert rate | Always alert | Never alert |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for scheme in SCHEMES:
        r = run_scheme(df, scheme, PriorModel, "prior_rate")
        m = r.metrics
        print(f"| {scheme} | prior_rate | {m['n']:,} | {m['auc']:.4f} | {m['brier']:.4f} | {m['ece']:.4f} | {m['log_loss']:.4f} | "
              f"{m['cost_per_job']:.4f} | {m['alert_rate']:.3f} | {m['policy_always_alert']:.4f} | {m['policy_never_alert']:.4f} |")


if __name__ == "__main__":
    main()
