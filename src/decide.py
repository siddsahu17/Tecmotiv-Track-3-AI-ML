"""Requirement 5: the decision rule, kept readable on purpose.

    decision = -1 (review) if ANY out-of-distribution (OOD) rule fires for the job
             =  1 (alert)  if p_fail > ALERT_THRESHOLD = FP / (FP + FN) = 2 / 22
             =  0 (ok)     otherwise

Review costs 4, alerting costs at most 2, so review is never the cheaper action for a probability we
trust. It is used only when the input looks unlike the training data, i.e. when p itself can't be trusted.

OOD rules (checked in this order; every rule that fires is reported, the first one leads the reasons):
  bad_timestamp        job_start_ts missing or not "YYYY-MM-DD HH:MM:SS"
  time_mismatch        hour_of_day / day_of_week disagree with job_start_ts
  missing_value        a required job-start field is empty or not a number
  out_of_range         a numeric field outside the training [min, max] (artifacts/train_stats.json)
  unseen_category      file_type / protocol / source / region / chunk_size_mb value never seen in training
  unseen_tenant        tenant_id never seen in training (only if REVIEW_ON_UNSEEN_TENANT)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ALERT_THRESHOLD,
    CATEGORICAL,
    NUMERIC,
    OOD_BOUNDS,
    REVIEW_ON_UNSEEN_TENANT,
    TENANT_COL,
    TS_COL,
)
from src.features import coerce_job_start, fit_categories

# chunk_size_mb is numeric for the model but only takes 5 documented values: an unseen value is a new category.
DISCRETE_NUMERIC = ["chunk_size_mb"]
BOUND_KEYS = {"min_max": ("min", "max"), "p0.1_p99.9": ("p0.1", "p99.9")}


def compute_train_stats(train_df: pd.DataFrame) -> dict[str, Any]:
    """Everything the OOD rules need, from the model's training rows (saved as artifacts/train_stats.json)."""
    x = coerce_job_start(train_df)
    bounds = {c: {"min": float(x[c].min()), "p0.1": float(x[c].quantile(0.001)),
                  "p99.9": float(x[c].quantile(0.999)), "max": float(x[c].max())} for c in NUMERIC}
    return {
        "n_rows": int(len(x)),
        "ts_min": str(x[TS_COL].min()),
        "ts_max": str(x[TS_COL].max()),
        "categories": fit_categories(train_df),
        "discrete_values": {c: sorted(float(v) for v in x[c].dropna().unique()) for c in DISCRETE_NUMERIC},
        "tenants": sorted(x[TENANT_COL].dropna().unique().tolist()),
        "numeric_bounds": bounds,
        "bounds_kind": OOD_BOUNDS,
    }


def ood_flags(df: pd.DataFrame, stats: dict[str, Any], review_on_unseen_tenant: bool = REVIEW_ON_UNSEEN_TENANT
              ) -> list[list[dict[str, Any]]]:
    """Per row, the list of OOD rules that fired ({rule, feature, value, detail}); empty list = in distribution."""
    x = coerce_job_start(df)
    n = len(x)
    flags: list[list[dict[str, Any]]] = [[] for _ in range(n)]

    def add(mask: np.ndarray, rule: str, feature: str, detail_fn) -> None:
        for i in np.flatnonzero(mask):
            v = x[feature].iloc[i] if feature in x else None
            flags[i].append({"rule": rule, "feature": feature, "value": None if pd.isna(v) else
                             (v.item() if hasattr(v, "item") else str(v)), "detail": detail_fn(v)})

    ts = x[TS_COL]
    add(ts.isna().to_numpy(), "bad_timestamp", TS_COL, lambda v: "job_start_ts missing or unparseable")
    ok_ts = ts.notna()
    add((ok_ts & x["hour_of_day"].notna() & (x["hour_of_day"] != ts.dt.hour)).to_numpy(), "time_mismatch",
        "hour_of_day", lambda v: "hour_of_day does not match job_start_ts")
    add((ok_ts & x["day_of_week"].notna() & (x["day_of_week"] != ts.dt.day_of_week)).to_numpy(), "time_mismatch",
        "day_of_week", lambda v: "day_of_week does not match job_start_ts")
    for c in NUMERIC + CATEGORICAL:
        add(x[c].isna().to_numpy(), "missing_value", c, lambda v, c=c: f"{c} is missing or not a valid value")
    lo_key, hi_key = BOUND_KEYS[stats.get("bounds_kind", OOD_BOUNDS)]
    for c in NUMERIC:
        if c in DISCRETE_NUMERIC:
            continue
        b = stats["numeric_bounds"][c]
        add((x[c] < b[lo_key]).to_numpy() | (x[c] > b[hi_key]).to_numpy(), "out_of_range", c,
            lambda v, c=c, b=b: f"{c}={v:g} outside training range [{b[lo_key]:g}, {b[hi_key]:g}]")
    for c in DISCRETE_NUMERIC:
        known = stats["discrete_values"][c]
        add((x[c].notna() & ~x[c].isin(known)).to_numpy(), "unseen_category", c,
            lambda v, c=c: f"{c}={v:g} not seen in training")
    for c in CATEGORICAL:
        known = stats["categories"][c]
        add((x[c].notna() & ~x[c].isin(known)).to_numpy(), "unseen_category", c,
            lambda v, c=c: f"{c}='{v}' not seen in training")
    if review_on_unseen_tenant:
        add((x[TENANT_COL].notna() & ~x[TENANT_COL].isin(stats["tenants"])).to_numpy() | x[TENANT_COL].isna().to_numpy(),
            "unseen_tenant", TENANT_COL, lambda v: f"tenant_id='{v}' not seen in training")
    return flags


def decide(p_fail: np.ndarray, flags: list[list[dict[str, Any]]], threshold: float = ALERT_THRESHOLD) -> np.ndarray:
    """1 alert / 0 ok from the cost threshold, overridden by -1 review when any OOD rule fired."""
    d = (np.asarray(p_fail) > threshold).astype(int)
    ood = np.array([len(f) > 0 for f in flags], dtype=bool)
    d[ood] = -1
    return d
