"""The ONE feature pipeline. Training, src/predict.py and src/api.py all call these functions.

* `coerce_job_start(df)` keeps only the 15 job-start columns (anything else, leaky columns included,
  is dropped), coerces types and never raises: bad values become NaN / NaT.
* `fit_categories(df)` records the category values seen in training (saved to artifacts/categories.json).
* `build_features(df, categories)` returns the model matrix: raw safe features plus a few
  EDA-justified engineered features. Unseen or missing category values become "__unseen__".
  tenant_id and job_id are never model features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    ARCHIVE_TYPES,
    CATEGORICAL,
    HIGH_CONCURRENCY_MIN,
    HIGH_QUEUE_MIN,
    ID_COL,
    JOB_START_COLUMNS,
    NUMERIC,
    TENANT_COL,
    TS_COL,
    TS_FORMAT,
    UNSEEN,
)

# Engineered features (each justified in reports/eda.md, sections 4-5).
ENGINEERED = ["log_size_mb", "log_n_chunks", "high_concurrency", "high_queue", "is_archive"]
MODEL_FEATURES = CATEGORICAL + NUMERIC + ENGINEERED

# Which raw input each model feature comes from: explanations are reported per raw input.
FEATURE_SOURCE = {
    **{c: c for c in CATEGORICAL + NUMERIC},
    "log_size_mb": "size_mb",
    "log_n_chunks": "size_mb/chunk_size_mb",
    "high_concurrency": "concurrent_jobs",
    "high_queue": "queue_depth",
    "is_archive": "file_type",
}


def coerce_job_start(df: pd.DataFrame) -> pd.DataFrame:
    """Select and type the 15 job-start columns. Missing columns are added as empty; never raises."""
    out = pd.DataFrame(index=df.index)
    for col in JOB_START_COLUMNS:
        s = df[col] if col in df.columns else pd.Series(np.nan, index=df.index)
        if col in CATEGORICAL or col in (ID_COL, TENANT_COL):
            s = s.astype("string").str.strip().replace("", pd.NA)
            out[col] = s.astype(object).where(s.notna(), None)  # plain str / None
        elif col == TS_COL:
            out[col] = pd.to_datetime(s.astype("string"), format=TS_FORMAT, errors="coerce")
        else:
            out[col] = pd.to_numeric(s, errors="coerce").astype(float)
    return out


def fit_categories(df: pd.DataFrame) -> dict[str, list[str]]:
    """Category values seen in the training frame (sorted, so the encoding is deterministic)."""
    clean = coerce_job_start(df)
    return {c: sorted(clean[c].dropna().unique().tolist()) for c in CATEGORICAL}


def _encode_categorical(s: pd.Series, known: list[str]) -> pd.Categorical:
    vals = s.where(s.isin(known), UNSEEN)
    return pd.Categorical(vals, categories=[*known, UNSEEN])


def build_features(df: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    """Model matrix with columns MODEL_FEATURES. Works on raw or already-coerced frames."""
    x = coerce_job_start(df)
    out = pd.DataFrame(index=df.index)
    for c in CATEGORICAL:
        out[c] = _encode_categorical(x[c], categories[c])
    for c in NUMERIC:
        out[c] = x[c]
    size = x["size_mb"].where(x["size_mb"] > 0)
    chunk = x["chunk_size_mb"].where(x["chunk_size_mb"] > 0)
    out["log_size_mb"] = np.log1p(size)
    out["log_n_chunks"] = np.log1p(np.ceil(size / chunk))
    out["high_concurrency"] = (x["concurrent_jobs"] >= HIGH_CONCURRENCY_MIN).astype(float).where(x["concurrent_jobs"].notna())
    out["high_queue"] = (x["queue_depth"] >= HIGH_QUEUE_MIN).astype(float).where(x["queue_depth"].notna())
    out["is_archive"] = x["file_type"].isin(ARCHIVE_TYPES).astype(float)
    return out[MODEL_FEATURES]
