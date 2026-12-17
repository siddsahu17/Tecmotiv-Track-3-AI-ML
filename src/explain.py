"""Requirement 7: top-3 reasons per prediction from REAL feature contributions (no generated text).

* LightGBM: `pred_contrib=True` = exact TreeSHAP values in log-odds space of the UNCALIBRATED model
  (calibration is a monotone map applied afterwards, so it changes p_fail but not the ranking of reasons).
* Logistic regression: coefficient x transformed (one-hot / standardised) value, also in log-odds space.
* EBM: per-term scores from `eval_terms`, log-odds space.
Contributions of engineered features are summed back onto the raw input they come from
(src.features.FEATURE_SOURCE), e.g. size_mb + log_size_mb -> "size_mb".
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import CATEGORICAL, N_REASONS
from src.features import FEATURE_SOURCE, coerce_job_start
from src.models import EBMModel, LGBMModel, LogisticModel


def raw_contributions(model: Any, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """(per-feature contributions, bias) in log-odds space; bias + row sum = model log-odds."""
    if isinstance(model, LGBMModel):
        raw = model.raw_contributions(X)
        return pd.DataFrame(raw[:, :-1], columns=X.columns, index=X.index), raw[:, -1]
    if isinstance(model, LogisticModel):
        pre, lr = model.pipe_.named_steps["pre"], model.pipe_.named_steps["lr"]
        Z = pre.transform(model._prep(X))
        contrib = Z * lr.coef_[0]
        names = pre.get_feature_names_out()
        source = []
        for nm in names:
            kind, col = nm.split("__", 1)
            source.append(next(c for c in CATEGORICAL if col.startswith(c + "_")) if kind == "cat" else col)
        df = pd.DataFrame(contrib, columns=names, index=X.index).T.groupby(source, sort=False).sum().T
        return df, np.full(len(X), lr.intercept_[0])
    if isinstance(model, EBMModel):
        ebm = model.model_
        scores = ebm.eval_terms(model._prep(X))
        names = [" & ".join(ebm.feature_names_in_[i] for i in t) for t in ebm.term_features_]
        return pd.DataFrame(scores, columns=names, index=X.index), np.full(len(X), float(ebm.intercept_[0]))
    return pd.DataFrame(np.zeros((len(X), X.shape[1])), columns=X.columns, index=X.index), np.zeros(len(X))


def _source(name: str) -> str:
    return " & ".join(dict.fromkeys(FEATURE_SOURCE.get(p, p) for p in name.split(" & ")))


def grouped_contributions(model: Any, X: pd.DataFrame) -> pd.DataFrame:
    contrib, _ = raw_contributions(model, X)
    return contrib.T.groupby([_source(c) for c in contrib.columns], sort=False).sum().T


def _display_value(row: pd.Series, source: str) -> Any:
    if source == "size_mb/chunk_size_mb":
        return f"{row['size_mb']:g}/{row['chunk_size_mb']:g}" if pd.notna(row["size_mb"]) and pd.notna(row["chunk_size_mb"]) else None
    parts = [p for p in source.split(" & ") if p in row.index]
    vals = [row[p] for p in parts]
    vals = [None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in vals]
    return vals[0] if len(vals) == 1 else " & ".join(str(v) for v in vals)


def build_reasons(raw_df: pd.DataFrame, model: Any, X: pd.DataFrame, flags: list[list[dict[str, Any]]],
                  n: int = N_REASONS) -> list[list[dict[str, Any]]]:
    """Per row: OOD rules that fired come first (review), then the largest |contribution| inputs; n reasons total."""
    grouped = grouped_contributions(model, X)
    vals = grouped.to_numpy()
    order = np.argsort(-np.abs(vals), axis=1, kind="stable")[:, :n]
    cols = grouped.columns.to_numpy()
    raw = coerce_job_start(raw_df)
    out = []
    for i in range(len(X)):
        reasons = [{"feature": f["feature"], "value": f["value"], "contribution": None,
                    "direction": f"review: {f['rule']}", "detail": f["detail"]} for f in flags[i]]
        row = raw.iloc[i]
        for j in order[i]:
            c = float(vals[i, j])
            reasons.append({"feature": str(cols[j]), "value": _display_value(row, str(cols[j])),
                            "contribution": round(c, 6), "direction": "raises risk" if c > 0 else "lowers risk",
                            "detail": None})
        out.append(reasons[:n])
    return out
