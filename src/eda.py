"""Exploratory data analysis for the IMDX failure early-warning project.

Run with `make eda` (or `python -m src.eda`). It reads data/train.csv and writes:
  * reports/figures/eda/*.png  (one figure per PNG)
  * reports/eda.md             (every figure + a takeaway generated from the computed numbers)
  * reports/eda_summary.json   (every number quoted in eda.md, for later steps to read)

Every plotting function returns a matplotlib Figure and never saves, so notebooks/01_eda.ipynb
can call the same functions and show the same plots inline.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from scipy.stats import chi2_contingency, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CATEGORICAL_FEATURES,
    COST_ABSTAIN,
    COST_FN,
    COST_FP,
    DATA_PATH,
    DOCUMENTED_CATEGORIES,
    EDA_FIG_DIR,
    EDA_REPORT_PATH,
    EDA_SUMMARY_PATH,
    ID_COL,
    LEAKY_COLS,
    NUMERIC_FEATURES,
    REPORTS_DIR,
    SEED,
    TARGET,
    TENANT_COL,
    TEST_START,
    TS_COL,
    alert_threshold,
)

# --- Plot style (one consistent colour for "failed") ---------------------------
FAIL_COLOR = "#c0392b"  # failed jobs / failure rates
OK_COLOR = "#2e86c1"  # succeeded jobs
LEAK_COLOR = "#8e44ad"  # leaky columns in the AUC chart
SAFE_COLOR = "#7f8c8d"  # job-start columns in the AUC chart
DPI = 120
MIN_CELL_N = 50  # interaction-heatmap cells with fewer jobs are hidden
LOW_CARD_MAX = 25  # numeric columns with <= this many distinct values are treated value-by-value
LOG_X_COLS = {"size_mb", "dest_latency_ms"}
DERIVED_COLS = ["month", "iso_week"]  # added by load_data, never features
DRIFT_COLS = ["size_mb", "concurrent_jobs", "queue_depth", "dest_latency_ms"]
REF_LABEL, CUR_LABEL = "Jan-May", "June"

# Interaction buckets: equal-width, readable edges (right-open).
SIZE_EDGES = [0, 1, 10, 100, 1_000, 10_000, np.inf]
SIZE_LABELS = ["<1", "1-10", "10-100", "100-1k", "1k-10k", ">=10k"]
CONC_EDGES = [0, 4, 8, 12, 16, np.inf]
CONC_LABELS = ["0-3", "4-7", "8-11", "12-15", "16+"]
QUEUE_EDGES = [0, 25, 50, 75, 100, 125, np.inf]
QUEUE_LABELS = ["0-24", "25-49", "50-74", "75-99", "100-124", "125+"]


# =============================================================================
# Loading & generic helpers
# =============================================================================
def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read train.csv, parse the timestamp and add month / ISO-week helper columns (EDA only)."""
    df = pd.read_csv(path)
    df[TS_COL] = pd.to_datetime(df[TS_COL], format="%Y-%m-%d %H:%M:%S")
    df["month"] = df[TS_COL].dt.month
    df["iso_week"] = df[TS_COL].dt.isocalendar().week.astype(int)
    return df


def wilson_ci(k: Any, n: Any, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """95% Wilson score interval for a binomial proportion (vectorised)."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def rate_table(df: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Jobs (n), failures (k), failure rate and Wilson CI per group."""
    g = df.groupby(by, observed=True, dropna=False)[TARGET].agg(n="size", k="sum")
    g["rate"] = g["k"] / g["n"]
    g["lo"], g["hi"] = wilson_ci(g["k"], g["n"])
    return g


def overall_rate(df: pd.DataFrame) -> float:
    return float(df[TARGET].mean())


def fmt_num(x: float) -> str:
    """Compact number for labels: thousands separators from 1,000 up, else 4 significant digits."""
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.4g}"


def table_records(tbl: pd.DataFrame) -> dict[str, dict[str, float]]:
    """rate_table -> {group: {n, k, rate, lo, hi}} for the JSON summary."""
    return {str(idx): {c: tbl.loc[idx, c] for c in ["n", "k", "rate", "lo", "hi"]} for idx in tbl.index}


def _new_fig(figsize: tuple[float, float] = (8, 4.5)) -> tuple[Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)
    return fig, ax


def plot_rate_bars(
    tbl: pd.DataFrame,
    title: str,
    xlabel: str,
    overall: float,
    labels: list[str] | None = None,
    figsize: tuple[float, float] = (8, 4.5),
    rotate: int = 0,
) -> Figure:
    """Failure rate per group with Wilson 95% CI, n= labels and the overall rate as a dashed line."""
    fig, ax = _new_fig(figsize)
    x = np.arange(len(tbl))
    labels = labels if labels is not None else [str(i) for i in tbl.index]
    yerr = np.vstack([tbl["rate"] - tbl["lo"], tbl["hi"] - tbl["rate"]])
    ax.bar(x, tbl["rate"], color=FAIL_COLOR, alpha=0.8, yerr=yerr, capsize=3, ecolor="black", width=0.7)
    ax.axhline(overall, ls="--", color="black", lw=1, label=f"overall failure rate {overall:.1%}")
    many = len(tbl) > 12
    for xi, hi, n in zip(x, tbl["hi"], tbl["n"]):
        ax.text(xi, hi + 0.004, f"n={int(n):,}", ha="center", va="bottom", fontsize=6 if many else 8,
                rotation=90 if many else 0)
    ax.set_xticks(x, labels, rotation=rotate, ha="right" if rotate else "center", fontsize=8 if many else 9)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(0, max(float(tbl["hi"].max()) * (1.35 if many else 1.2), overall * 1.5))
    ax.set_ylabel("failure rate (95% Wilson CI)")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def plot_rate_heatmap(
    rate: pd.DataFrame,
    n: pd.DataFrame,
    title: str,
    xlabel: str,
    ylabel: str,
    min_n: int = MIN_CELL_N,
    annotate_n: bool = True,
    figsize: tuple[float, float] = (8, 5),
) -> Figure:
    """Failure-rate heatmap; cells with n < min_n are greyed out and labelled."""
    fig, ax = _new_fig(figsize)
    shown = rate.where(n >= min_n)
    cmap = plt.get_cmap("Reds").copy()
    cmap.set_bad("#dddddd")
    vals = shown.to_numpy(dtype=float)
    vmin, vmax = np.nanmin(vals), np.nanmax(vals)
    im = ax.imshow(np.ma.masked_invalid(vals), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    small = vals.size > 60
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            cnt = n.iloc[i, j]
            cnt = 0 if pd.isna(cnt) else int(cnt)
            if cnt < min_n:
                txt, color = f"n<{min_n}", "black"
            else:
                v = vals[i, j]
                txt = f"{v:.0%}" if small else f"{v:.1%}"
                if annotate_n:
                    txt += f"\nn={cnt:,}"
                color = "white" if v > vmin + 0.6 * (vmax - vmin) else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=6 if small else 8, color=color)
    ax.set_xticks(range(rate.shape[1]), [str(c) for c in rate.columns])
    ax.set_yticks(range(rate.shape[0]), [str(r) for r in rate.index])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("failure rate")
    cbar.ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.tight_layout()
    return fig


def crosstab_rate(df: pd.DataFrame, row: str, col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    g = df.groupby([row, col], observed=True)[TARGET].agg(["mean", "size"])
    return g["mean"].unstack(), g["size"].unstack().fillna(0).astype(int)


# =============================================================================
# 1. Data health
# =============================================================================
def column_overview(df: pd.DataFrame) -> pd.DataFrame:
    raw = df.drop(columns=DERIVED_COLS)
    return pd.DataFrame({
        "dtype": raw.dtypes.astype(str),
        "n_unique": raw.nunique(dropna=True),
        "n_missing": raw.isna().sum(),
        "pct_missing": raw.isna().mean(),
        "role": ["target" if c == TARGET else "LEAKY (post-job)" if c in LEAKY_COLS
                 else "identifier" if c in (ID_COL, TENANT_COL) else "job-start" for c in raw.columns],
    })


def fig_missing_values(df: pd.DataFrame) -> Figure:
    miss = df.drop(columns=DERIVED_COLS).isna().sum()
    fig, ax = _new_fig((9, 4.5))
    colors = [LEAK_COLOR if c in LEAKY_COLS else SAFE_COLOR for c in miss.index]
    ax.bar(range(len(miss)), miss.values, color=colors)
    for i, v in enumerate(miss.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(miss)), miss.index, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("missing values (count)")
    ax.set_xlabel("column (purple = leaky post-job column)")
    ax.set_title(f"Missing values per column (n={len(df):,} rows)")
    fig.tight_layout()
    return fig


def health_checks(df: pd.DataFrame) -> dict[str, Any]:
    raw = df.drop(columns=DERIVED_COLS)
    ts = df[TS_COL]
    unexpected = {}
    for col, allowed in DOCUMENTED_CATEGORIES.items():
        extra = sorted(set(df[col].dropna().unique()) - set(allowed), key=str)
        missing = sorted(set(allowed) - set(df[col].dropna().unique()), key=str)
        unexpected[col] = {"undocumented_values": [str(v) for v in extra], "documented_but_absent": [str(v) for v in missing]}
    err_missing = df["error_code"].isna()
    return {
        "n_rows": len(df),
        "n_cols": raw.shape[1],
        "duplicate_job_id": int(df[ID_COL].duplicated().sum()),
        "duplicate_rows_excl_job_id": int(raw.drop(columns=[ID_COL]).duplicated().sum()),
        "hour_of_day_mismatch": int((ts.dt.hour != df["hour_of_day"]).sum()),
        "day_of_week_mismatch": int((ts.dt.day_of_week != df["day_of_week"]).sum()),
        "ts_min": str(ts.min()),
        "ts_max": str(ts.max()),
        "missing_per_column": {c: int(v) for c, v in raw.isna().sum().items()},
        "error_code_missing_iff_success": int((err_missing != (df[TARGET] == 0)).sum()) == 0,
        "category_check": unexpected,
    }


# =============================================================================
# 2. Target
# =============================================================================
def fig_rate_over_time(df: pd.DataFrame, period: str) -> Figure:
    """Failure rate per month or ISO week (line + CI band) with job counts as bars on a second axis."""
    tbl = rate_table(df, period)
    overall = overall_rate(df)
    fig, ax = _new_fig((9, 4.5))
    ax2 = ax.twinx()
    x = tbl.index.to_numpy()
    ax2.bar(x, tbl["n"], color=SAFE_COLOR, alpha=0.25, width=0.8, label="jobs (right axis)")
    ax2.set_ylabel("jobs")
    ax.fill_between(x, tbl["lo"], tbl["hi"], color=FAIL_COLOR, alpha=0.2, label="95% Wilson CI")
    ax.plot(x, tbl["rate"], marker="o", color=FAIL_COLOR, label="failure rate")
    ax.axhline(overall, ls="--", color="black", lw=1, label=f"overall {overall:.1%}")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(0, max(0.35, float(tbl["hi"].max()) * 1.1))
    ax.set_ylabel("failure rate")
    if period == "month":
        ax.set_xticks(x, [pd.Timestamp(2026, int(m), 1).strftime("%b") for m in x])
        for xi, n in zip(x, tbl["n"]):
            ax2.text(xi, n, f"n={n:,}", ha="center", va="bottom", fontsize=7)
        ax.set_xlabel("month (2026)")
    else:
        ax.set_xticks(x, [f"W{int(w):02d}" for w in x], rotation=90, fontsize=7)
        ax.set_xlabel("ISO week (2026); partial first/last weeks have fewer jobs")
    ax.set_title(f"Failure rate by {'month' if period == 'month' else 'ISO week'}")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7, ncol=2)
    fig.tight_layout()
    return fig


def target_stats(df: pd.DataFrame) -> dict[str, Any]:
    k, n = int(df[TARGET].sum()), len(df)
    lo, hi = wilson_ci(k, n)
    by_week = rate_table(df, "iso_week")
    full_weeks = by_week[by_week["n"] >= 0.8 * by_week["n"].median()]
    by_month = rate_table(df, "month")
    chi_p = chi2_contingency(pd.crosstab(df["month"], df[TARGET]))[1]
    return {
        "n_failed": k,
        "fail_rate": k / n,
        "fail_rate_ci": [float(lo), float(hi)],
        "by_month": table_records(by_month),
        "by_week": table_records(by_week),
        "month_rate_min": float(by_month["rate"].min()),
        "month_rate_max": float(by_month["rate"].max()),
        "week_rate_min_full_weeks": float(full_weeks["rate"].min()),
        "week_rate_max_full_weeks": float(full_weeks["rate"].max()),
        "month_vs_failed_chi2_p": float(chi_p),
    }


# =============================================================================
# 3. Leakage check
# =============================================================================
def oof_target_encode(cat: pd.Series, y: np.ndarray, cv: StratifiedKFold) -> np.ndarray:
    """Out-of-fold mean target per category, so high-cardinality columns (job_id) cannot memorise the label."""
    out = np.empty(len(cat))
    y_s = pd.Series(y, index=cat.index)
    for tr, te in cv.split(np.zeros(len(y)), y):
        means = y_s.iloc[tr].groupby(cat.iloc[tr]).mean()
        out[te] = cat.iloc[te].map(means).astype(float).fillna(y[tr].mean()).to_numpy()
    return out


def single_feature_auc(df: pd.DataFrame) -> pd.DataFrame:
    """ROC AUC of every raw column used alone as a score (direction-free: max(AUC, 1-AUC))."""
    y = df[TARGET].to_numpy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for col in df.columns.drop([TARGET, *DERIVED_COLS]):
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            score, kind = s.astype("int64").to_numpy(dtype=float), "timestamp as number"
        elif pd.api.types.is_numeric_dtype(s):
            score, kind = s.to_numpy(dtype=float), "numeric"
        else:
            score, kind = oof_target_encode(s.fillna("<missing>").astype(str), y, cv), "categorical (5-fold OOF target mean)"
        auc = roc_auc_score(y, score)
        rows.append({"column": col, "kind": kind, "auc_raw": auc, "auc": max(auc, 1 - auc), "leaky": col in LEAKY_COLS})
    return pd.DataFrame(rows).sort_values("auc").reset_index(drop=True)


def fig_single_feature_auc(auc_df: pd.DataFrame) -> Figure:
    fig, ax = _new_fig((8, 6.5))
    colors = [LEAK_COLOR if lk else SAFE_COLOR for lk in auc_df["leaky"]]
    ax.barh(auc_df["column"], auc_df["auc"], color=colors)
    for i, v in enumerate(auc_df["auc"]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=7)
    ax.axvline(0.5, ls="--", color="black", lw=1, label="0.5 = no signal")
    ax.set_xlim(0.45, 1.05)
    ax.set_xlabel("single-feature ROC AUC, max(AUC, 1-AUC)")
    ax.set_ylabel("column")
    ax.set_title("Single-feature AUC vs failed (purple = leaky, NOT usable)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=LEAK_COLOR), plt.Rectangle((0, 0), 1, 1, color=SAFE_COLOR)]
    ax.legend(handles + ax.get_legend_handles_labels()[0],
              ["leaky (known only after job ends)", "known at job start / id", "0.5 = no signal"],
              loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def fig_error_code_crosstab(df: pd.DataFrame) -> Figure:
    ct = pd.crosstab(df["error_code"].fillna("<empty>"), df[TARGET])
    fig, ax = _new_fig((6, 4.5))
    im = ax.imshow(ct.to_numpy(), cmap="Purples", aspect="auto")
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.iloc[i, j]
            ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=9,
                    color="white" if v > ct.to_numpy().max() * 0.6 else "black")
    ax.set_xticks([0, 1], ["failed = 0", "failed = 1"])
    ax.set_yticks(range(ct.shape[0]), ct.index)
    ax.set_xlabel("target")
    ax.set_ylabel("error_code")
    ax.set_title("LEAKY: error_code vs failed (job counts)")
    fig.colorbar(im, ax=ax).set_label("jobs")
    fig.tight_layout()
    return fig


def fig_retry_count(df: pd.DataFrame) -> Figure:
    share = pd.crosstab(df["retry_count"], df[TARGET], normalize="columns")
    fig, ax = _new_fig((7, 4.5))
    x = np.arange(len(share))
    ax.bar(x - 0.2, share[0], width=0.4, color=OK_COLOR, label=f"succeeded (n={(df[TARGET] == 0).sum():,})")
    ax.bar(x + 0.2, share[1], width=0.4, color=FAIL_COLOR, label=f"failed (n={(df[TARGET] == 1).sum():,})")
    ax.set_xticks(x, share.index)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("retry_count")
    ax.set_ylabel("share of jobs within group")
    ax.set_title("LEAKY: retry_count distribution by outcome")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def _split_hist(ax: plt.Axes, df: pd.DataFrame, values: pd.Series, bins: np.ndarray) -> None:
    """Overlay per-outcome histograms, each normalised to its own group size."""
    for f, color, name in [(0, OK_COLOR, "succeeded"), (1, FAIL_COLOR, "failed")]:
        v = values[df[TARGET] == f].dropna()
        w = np.full(len(v), 1 / len(v))
        ax.hist(v, bins=bins, weights=w, color=color, alpha=0.3)
        ax.hist(v, bins=bins, weights=w, color=color, histtype="step", lw=1.5, label=f"{name} (n={len(v):,})")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylabel("share of jobs within group")


def fig_duration(df: pd.DataFrame) -> Figure:
    fig, ax = _new_fig((8, 4.5))
    v = df["actual_duration_s"] + 1
    _split_hist(ax, df, v, np.logspace(0, np.log10(v.max()), 50))
    ax.set_xscale("log")
    ax.set_xlabel("actual_duration_s + 1 (log scale)")
    ax.set_title("LEAKY: actual_duration_s distribution by outcome")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def partial_bytes_ratio(df: pd.DataFrame) -> pd.Series:
    """partial_bytes_transferred as a fraction of the declared size (size_mb in MiB)."""
    return df["partial_bytes_transferred"] / (df["size_mb"] * 2**20)


def fig_partial_bytes_ratio(df: pd.DataFrame) -> Figure:
    fig, ax = _new_fig((8, 4.5))
    _split_hist(ax, df, partial_bytes_ratio(df).clip(upper=1.05), np.arange(-0.0125, 1.0626, 0.025))  # 1.0 sits mid-bin
    ax.set_xlabel("partial_bytes_transferred / (size_mb x 2^20)")
    ax.set_title("LEAKY: bytes transferred as a fraction of declared size")
    ax.legend(fontsize=8, loc="upper center")
    fig.tight_layout()
    return fig


def leakage_stats(df: pd.DataFrame, auc_df: pd.DataFrame) -> dict[str, Any]:
    ratio = partial_bytes_ratio(df)
    full = np.isclose(ratio, 1.0, atol=1e-3)
    ok, fail = df[TARGET] == 0, df[TARGET] == 1
    ct = pd.crosstab(df["error_code"].fillna("<empty>"), df[TARGET])
    return {
        "auc": {r.column: {"auc": r.auc, "auc_raw": r.auc_raw, "kind": r.kind, "leaky": bool(r.leaky)}
                for r in auc_df.itertuples()},
        "error_code_crosstab": {str(i): {str(c): int(ct.loc[i, c]) for c in ct.columns} for i in ct.index},
        "partial_ratio_eq_1_share_success": float(full[ok].mean()),
        "partial_ratio_eq_1_share_failed": float(full[fail].mean()),
        "partial_ratio_max_failed": float(ratio[fail].max()),
        "partial_ratio_rule_accuracy": float(((~full).astype(int) == df[TARGET]).mean()),
        "retry_zero_share_success": float((df.loc[ok, "retry_count"] == 0).mean()),
        "retry_zero_share_failed": float((df.loc[fail, "retry_count"] == 0).mean()),
        "duration_median_success": float(df.loc[ok, "actual_duration_s"].median()),
        "duration_median_failed": float(df.loc[fail, "actual_duration_s"].median()),
    }


# =============================================================================
# 4. Categorical features
# =============================================================================
def fig_categorical_rate(df: pd.DataFrame, col: str) -> Figure:
    tbl = rate_table(df, col).sort_values("rate")
    return plot_rate_bars(tbl, f"Failure rate by {col}", col, overall_rate(df))


def categorical_stats(df: pd.DataFrame, col: str) -> dict[str, Any]:
    tbl = rate_table(df, col)
    return {
        "by_value": table_records(tbl),
        "chi2_p": float(chi2_contingency(pd.crosstab(df[col], df[TARGET]))[1]),
        "max_rate_value": str(tbl["rate"].idxmax()),
        "min_rate_value": str(tbl["rate"].idxmin()),
    }


# =============================================================================
# 5. Numeric features
# =============================================================================
def is_low_card(s: pd.Series) -> bool:
    return s.nunique() <= LOW_CARD_MAX


def fig_numeric_distribution(df: pd.DataFrame, col: str) -> Figure:
    s = df[col]
    fig, ax = _new_fig((8, 4.5))
    if is_low_card(s):
        share = pd.crosstab(s, df[TARGET], normalize="columns")
        x = np.arange(len(share))
        ax.bar(x - 0.2, share[0], width=0.4, color=OK_COLOR, label=f"succeeded (n={(df[TARGET] == 0).sum():,})")
        ax.bar(x + 0.2, share[1], width=0.4, color=FAIL_COLOR, label=f"failed (n={(df[TARGET] == 1).sum():,})")
        ax.set_xticks(x, share.index, fontsize=8)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_ylabel("share of jobs within group")
        ax.set_xlabel(col)
    elif col in LOG_X_COLS:
        pos = s[s > 0]
        _split_hist(ax, df, s.where(s > 0), np.logspace(np.log10(pos.min()), np.log10(s.max()), 50))
        ax.set_xscale("log")
        n_zero = int((s <= 0).sum())
        ax.set_xlabel(f"{col} (log scale" + (f"; {n_zero} zero values not shown)" if n_zero else ")"))
    else:
        _split_hist(ax, df, s, np.linspace(s.min(), s.max(), 41))
        ax.set_xlabel(col)
    ax.set_title(f"Distribution of {col} by outcome")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def numeric_rate_table(df: pd.DataFrame, col: str) -> tuple[pd.DataFrame, list[str], str]:
    """Failure rate per value (low-cardinality) or per decile, with display labels."""
    s = df[col]
    if is_low_card(s):
        tbl = rate_table(df, col)
        return tbl, [str(i) for i in tbl.index], "value"
    bucket, edges = pd.qcut(s, 10, duplicates="drop", retbins=True)
    tbl = rate_table(df.assign(_bucket=bucket.cat.codes), "_bucket")
    labels = [f"{fmt_num(edges[i])}-{fmt_num(edges[i + 1])}" for i in tbl.index]
    tbl.index = labels
    return tbl, labels, "decile"


def fig_numeric_rate(df: pd.DataFrame, col: str) -> Figure:
    tbl, labels, mode = numeric_rate_table(df, col)
    many = len(tbl) > 12
    return plot_rate_bars(
        tbl, f"Failure rate by {col} ({'per value' if mode == 'value' else 'per decile'})",
        col + (" decile range" if mode == "decile" else ""), overall_rate(df), labels=labels,
        figsize=(10 if many else 8, 4.5), rotate=0 if mode == "value" and not many else 45,
    )


def stump_split(df: pd.DataFrame, col: str, min_leaf: int = 1000) -> dict[str, float] | None:
    """Best single threshold (depth-1 tree, each side >= min_leaf jobs): a data-driven threshold-effect finder."""
    tree = DecisionTreeClassifier(max_depth=1, min_samples_leaf=min_leaf, random_state=SEED)
    tree.fit(df[[col]], df[TARGET])
    if tree.tree_.node_count < 3:
        return None
    thr = float(tree.tree_.threshold[0])
    le = df[col] <= thr
    r_le, r_gt = df.loc[le, TARGET].mean(), df.loc[~le, TARGET].mean()
    return {"threshold": thr, "n_le": int(le.sum()), "rate_le": float(r_le), "n_gt": int((~le).sum()),
            "rate_gt": float(r_gt), "ratio_gt_over_le": float(r_gt / r_le)}


def numeric_stats(df: pd.DataFrame, col: str) -> dict[str, Any]:
    tbl, _, mode = numeric_rate_table(df, col)
    rho, p = spearmanr(df[col], df[TARGET])
    return {
        "bucket_mode": mode,
        "by_bucket": table_records(tbl),
        "stump": stump_split(df, col),
        "spearman_with_failed": float(rho),
        "spearman_p": float(p),
        "describe": {k: float(v) for k, v in df[col].describe().items()},
    }


# =============================================================================
# 6. Interactions
# =============================================================================
def add_buckets(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(
        size_bucket=pd.cut(df["size_mb"], SIZE_EDGES, labels=SIZE_LABELS, right=False),
        concurrent_bucket=pd.cut(df["concurrent_jobs"], CONC_EDGES, labels=CONC_LABELS, right=False),
        queue_bucket=pd.cut(df["queue_depth"], QUEUE_EDGES, labels=QUEUE_LABELS, right=False),
    )


INTERACTIONS = {
    "protocol_x_size": ("protocol", "size_bucket", "Failure rate: protocol x size_mb bucket", "size_mb bucket", "protocol"),
    "concurrent_x_queue": ("concurrent_bucket", "queue_bucket", "Failure rate: concurrent_jobs x queue_depth",
                           "queue_depth bucket", "concurrent_jobs bucket"),
    "quota_x_protocol": ("quota_warning", "protocol", "Failure rate: quota_warning x protocol", "protocol", "quota_warning"),
}


def fig_interaction(df: pd.DataFrame, key: str) -> Figure:
    row, col, title, xlabel, ylabel = INTERACTIONS[key]
    rate, n = crosstab_rate(add_buckets(df), row, col)
    return plot_rate_heatmap(rate, n, f"{title} (cells n<{MIN_CELL_N} hidden)", xlabel, ylabel,
                             figsize=(8, 3.5) if key == "quota_x_protocol" else (8, 5))


def interaction_stats(df: pd.DataFrame) -> dict[str, Any]:
    d = add_buckets(df)
    out = {}
    for key, (row, col, *_rest) in INTERACTIONS.items():
        rate, n = crosstab_rate(d, row, col)
        cells = {f"{r}|{c}": {"rate": float(rate.loc[r, c]), "n": int(n.loc[r, c])}
                 for r in rate.index for c in rate.columns if not pd.isna(rate.loc[r, c])}
        shown = {k: v for k, v in cells.items() if v["n"] >= MIN_CELL_N}
        hi = max(shown, key=lambda k: shown[k]["rate"])
        lo = min(shown, key=lambda k: shown[k]["rate"])
        out[key] = {"cells": cells, "max_cell": hi, "max_rate": shown[hi]["rate"], "min_cell": lo,
                    "min_rate": shown[lo]["rate"], "n_hidden_cells": len(cells) - len(shown)}
    # Is the concurrency x queue effect additive? Compare the joint high-high cell to each factor alone.
    hc, hq = d["concurrent_jobs"] >= 16, d["queue_depth"] >= 100
    out["concurrent_queue_2x2"] = {
        f"conc>=16={a}|queue>=100={b}": {"rate": float(d.loc[(hc == a) & (hq == b), TARGET].mean()),
                                         "n": int(((hc == a) & (hq == b)).sum())}
        for a in (False, True) for b in (False, True)
    }
    return out


# =============================================================================
# 7. Outliers / odd values and OOD bounds
# =============================================================================
def odd_value_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        f"size_mb == max ({fmt_num(df['size_mb'].max())})": df["size_mb"] == df["size_mb"].max(),
        f"size_mb == min ({fmt_num(df['size_mb'].min())})": df["size_mb"] == df["size_mb"].min(),
        "dest_latency_ms >= 1000": df["dest_latency_ms"] >= 1000,
        "dest_latency_ms == 0": df["dest_latency_ms"] == 0,
        "chunk_size_mb > size_mb": df["chunk_size_mb"] > df["size_mb"],
        "concurrent_jobs == 0": df["concurrent_jobs"] == 0,
        "queue_depth == 0": df["queue_depth"] == 0,
    }


def outlier_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, m in odd_value_masks(df).items():
        k, n = int(df.loc[m, TARGET].sum()), int(m.sum())
        lo, hi = wilson_ci(k, n)
        rows.append({"group": name, "n": n, "k": k, "rate": k / n if n else np.nan, "lo": float(lo), "hi": float(hi)})
    return pd.DataFrame(rows).set_index("group")


def fig_outliers(df: pd.DataFrame) -> Figure:
    tbl = outlier_table(df)
    return plot_rate_bars(tbl, "Failure rate of odd / boundary values", "group", overall_rate(df),
                          figsize=(9, 5), rotate=30)


def point_masses(df: pd.DataFrame, cols: list[str], top: int = 3) -> dict[str, list[dict[str, float]]]:
    """Most frequent values of continuous columns: spikes reveal clipping or sentinel values."""
    out = {}
    for c in cols:
        vc = df[c].value_counts().head(top)
        out[c] = [{"value": float(v), "count": int(n), "share": float(n / len(df))} for v, n in vc.items()]
    return out


def ood_bounds(df: pd.DataFrame, cols: list[str]) -> dict[str, dict[str, float]]:
    return {c: {"min": float(df[c].min()), "p0.1": float(df[c].quantile(0.001)),
                "p99.9": float(df[c].quantile(0.999)), "max": float(df[c].max())} for c in cols}


def ood_flag_rates(ref: pd.DataFrame, cur: pd.DataFrame, cols: list[str]) -> dict[str, Any]:
    """Share of `cur` rows that bounds fitted on `ref` would send to review, for both candidate rules."""
    b = ood_bounds(ref, cols)
    out = {}
    for lo_key, hi_key, name in [("min", "max", "min_max"), ("p0.1", "p99.9", "p0.1_p99.9")]:
        per = {c: ((cur[c] < b[c][lo_key]) | (cur[c] > b[c][hi_key])) for c in cols}
        any_flag = np.logical_or.reduce([m.to_numpy() for m in per.values()])
        out[name] = {"any_feature": float(any_flag.mean()), "n_flagged": int(any_flag.sum()),
                     "per_feature": {c: float(m.mean()) for c, m in per.items()}}
    return out


# =============================================================================
# 8. Tenants
# =============================================================================
def tenant_table(df: pd.DataFrame) -> pd.DataFrame:
    return rate_table(df, TENANT_COL).sort_values("rate")


def fig_tenant_rate(df: pd.DataFrame) -> Figure:
    tbl = tenant_table(df)
    return plot_rate_bars(tbl, "Failure rate per tenant (sorted, 95% Wilson CI)", "tenant_id",
                          overall_rate(df), figsize=(15, 5), rotate=90)


def fig_tenant_jobs(df: pd.DataFrame) -> Figure:
    tbl = tenant_table(df)
    fig, ax = _new_fig((15, 4))
    ax.bar(range(len(tbl)), tbl["n"], color=SAFE_COLOR)
    ax.set_xticks(range(len(tbl)), tbl.index, rotation=90, fontsize=7)
    ax.set_xlabel("tenant_id (same order as the failure-rate chart)")
    ax.set_ylabel("jobs")
    ax.set_title("Jobs per tenant")
    fig.tight_layout()
    return fig


def tenant_period_rates(df: pd.DataFrame) -> pd.DataFrame:
    ref = df[df[TS_COL] < TEST_START]
    cur = df[df[TS_COL] >= TEST_START]
    return pd.DataFrame({"rate_ref": ref.groupby(TENANT_COL)[TARGET].mean(), "n_ref": ref.groupby(TENANT_COL).size(),
                         "rate_cur": cur.groupby(TENANT_COL)[TARGET].mean(), "n_cur": cur.groupby(TENANT_COL).size()})


def fig_tenant_stability(df: pd.DataFrame) -> Figure:
    t = tenant_period_rates(df).dropna()
    rho = spearmanr(t["rate_ref"], t["rate_cur"])[0]
    fig, ax = _new_fig((6, 6))
    ax.scatter(t["rate_ref"], t["rate_cur"], s=t["n_cur"] / 3, color=FAIL_COLOR, alpha=0.6,
               label="tenant (marker area ~ June jobs)")
    lim = [0, max(t["rate_ref"].max(), t["rate_cur"].max()) * 1.1]
    ax.plot(lim, lim, ls="--", color="black", lw=1, label="y = x")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel(f"tenant failure rate, {REF_LABEL}")
    ax.set_ylabel(f"tenant failure rate, {CUR_LABEL}")
    ax.set_title(f"Is a tenant's failure rate stable? Spearman rho = {rho:.2f} (n={len(t)} tenants)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def tenant_stats(df: pd.DataFrame) -> dict[str, Any]:
    tbl = tenant_table(df)
    overall = overall_rate(df)
    first = df.groupby(TENANT_COL)[TS_COL].min().dt.month
    last = df.groupby(TENANT_COL)[TS_COL].max().dt.month
    t = tenant_period_rates(df).dropna()
    rho, rho_p = spearmanr(t["rate_ref"], t["rate_cur"])
    # Do job-start features explain the tenant differences? Correlate tenant rate with tenant feature means.
    means = df.groupby(TENANT_COL)[NUMERIC_FEATURES].mean()
    corr = {c: float(spearmanr(means[c], tbl["rate"].reindex(means.index))[0]) for c in NUMERIC_FEATURES}
    ref_tenants = set(df.loc[df[TS_COL] < TEST_START, TENANT_COL])
    cur_tenants = set(df.loc[df[TS_COL] >= TEST_START, TENANT_COL])
    return {
        "n_tenants": int(len(tbl)),
        "jobs_min": int(tbl["n"].min()), "jobs_median": float(tbl["n"].median()), "jobs_max": int(tbl["n"].max()),
        "rate_min": float(tbl["rate"].min()), "rate_max": float(tbl["rate"].max()),
        "rate_min_tenant": str(tbl.index[0]), "rate_max_tenant": str(tbl.index[-1]),
        "n_ci_above_overall": int((tbl["lo"] > overall).sum()),
        "n_ci_below_overall": int((tbl["hi"] < overall).sum()),
        "chi2_p": float(chi2_contingency(pd.crosstab(df[TENANT_COL], df[TARGET]))[1]),
        "first_seen_month_counts": {int(k): int(v) for k, v in first.value_counts().sort_index().items()},
        "last_seen_month_counts": {int(k): int(v) for k, v in last.value_counts().sort_index().items()},
        "first_seen_month": {str(k): int(v) for k, v in first.items()},
        "june_tenants_not_in_jan_may": sorted(cur_tenants - ref_tenants),
        "ref_vs_june_rate_spearman": float(rho), "ref_vs_june_rate_spearman_p": float(rho_p),
        "tenant_rate_vs_mean_feature_spearman": corr,
        "by_tenant": table_records(tbl),
    }


# =============================================================================
# 9. Time & drift
# =============================================================================
DOW_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def fig_hour_dow(df: pd.DataFrame) -> Figure:
    rate, n = crosstab_rate(df, "hour_of_day", "day_of_week")
    rate.columns = n.columns = DOW_LABELS
    return plot_rate_heatmap(rate, n, f"Failure rate by hour x day of week (min cell n={int(n.min().min())})",
                             "day of week", "hour of day (UTC)", annotate_n=False, figsize=(7, 9))


def fig_month_boxplot(df: pd.DataFrame, col: str) -> Figure:
    fig, ax = _new_fig((8, 4.5))
    months = sorted(df["month"].unique())
    data = [df.loc[df["month"] == m, col].to_numpy() for m in months]
    if col in LOG_X_COLS:
        data = [d[d > 0] for d in data]
        ax.set_yscale("log")
    ax.boxplot(data, showfliers=False, medianprops={"color": FAIL_COLOR})
    ax.set_xticks(range(1, len(months) + 1),
                  [f"{pd.Timestamp(2026, int(m), 1):%b}\nn={len(d):,}" for m, d in zip(months, data)])
    ax.set_xlabel("month (2026)")
    ax.set_ylabel(col + (" (log scale, zeros dropped)" if col in LOG_X_COLS else ""))
    ax.set_title(f"{col} by month (boxes = IQR, whiskers = 1.5 IQR, outliers hidden)")
    fig.tight_layout()
    return fig


def psi(ref: pd.Series, cur: pd.Series, categorical: bool, eps: float = 1e-4) -> float:
    """Population Stability Index of `cur` against `ref` (deciles of ref for continuous columns)."""
    if categorical:
        cats = sorted(set(ref.unique()) | set(cur.unique()), key=str)
        p = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
        q = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
        edges[0], edges[-1] = -np.inf, np.inf
        p = np.histogram(ref, edges)[0] / len(ref)
        q = np.histogram(cur, edges)[0] / len(cur)
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def psi_table(df: pd.DataFrame) -> pd.DataFrame:
    ref = df[df[TS_COL] < TEST_START]
    cur = df[df[TS_COL] >= TEST_START]
    rows = []
    for c in CATEGORICAL_FEATURES + NUMERIC_FEATURES + [TENANT_COL]:
        cat = c in CATEGORICAL_FEATURES or c == TENANT_COL or is_low_card(df[c])
        v = psi(ref[c], cur[c], categorical=cat)
        rows.append({"feature": c, "psi": v, "binning": "per value" if cat else "Jan-May deciles",
                     "verdict": "stable (<0.1)" if v < 0.1 else "moderate (0.1-0.25)" if v < 0.25 else "major (>0.25)"})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def time_stats(df: pd.DataFrame) -> dict[str, Any]:
    rate, n = crosstab_rate(df, "hour_of_day", "day_of_week")
    ref = df[df[TS_COL] < TEST_START]
    cur = df[df[TS_COL] >= TEST_START]
    k_r, n_r, k_c, n_c = int(ref[TARGET].sum()), len(ref), int(cur[TARGET].sum()), len(cur)
    lo_r, hi_r = wilson_ci(k_r, n_r)
    lo_c, hi_c = wilson_ci(k_c, n_c)
    monthly_median = df.groupby("month")[DRIFT_COLS].median()
    return {
        "hour_dow_rate_min": float(np.nanmin(rate.to_numpy())), "hour_dow_rate_max": float(np.nanmax(rate.to_numpy())),
        "hour_dow_min_cell_n": int(n.min().min()),
        "hour_chi2_p": float(chi2_contingency(pd.crosstab(df["hour_of_day"], df[TARGET]))[1]),
        "dow_chi2_p": float(chi2_contingency(pd.crosstab(df["day_of_week"], df[TARGET]))[1]),
        "fail_rate_ref": k_r / n_r, "fail_rate_ref_ci": [float(lo_r), float(hi_r)],
        "fail_rate_june": k_c / n_c, "fail_rate_june_ci": [float(lo_c), float(hi_c)],
        "monthly_median": {c: {int(m): float(v) for m, v in monthly_median[c].items()} for c in DRIFT_COLS},
        "psi": {r.feature: {"psi": r.psi, "verdict": r.verdict} for r in psi_table(df).itertuples()},
    }


# =============================================================================
# 10. Correlations
# =============================================================================
def fig_spearman(df: pd.DataFrame) -> Figure:
    corr = df[NUMERIC_FEATURES].corr(method="spearman")
    fig, ax = _new_fig((7.5, 6.5))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(v) > 0.6 else "black")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    ax.set_title("Spearman correlation of numeric job-start features")
    fig.colorbar(im, ax=ax).set_label("Spearman rho")
    fig.tight_layout()
    return fig


def correlation_stats(df: pd.DataFrame) -> dict[str, Any]:
    corr = df[NUMERIC_FEATURES].corr(method="spearman")
    off = corr.where(~np.eye(len(corr), dtype=bool)).abs().stack()
    pair = off.idxmax()
    return {"matrix": {r: {c: float(corr.loc[r, c]) for c in corr.columns} for r in corr.index},
            "max_abs_offdiag": float(off.max()), "max_abs_pair": list(pair)}


# =============================================================================
# Orchestration
# =============================================================================
def all_figures(df: pd.DataFrame) -> dict[str, Any]:
    """name -> zero-arg callable producing the figure. Order = order in the report."""
    auc_df = single_feature_auc(df)
    figs: dict[str, Any] = {
        "s1_missing_values": lambda: fig_missing_values(df),
        "s2_fail_rate_by_month": lambda: fig_rate_over_time(df, "month"),
        "s2_fail_rate_by_iso_week": lambda: fig_rate_over_time(df, "iso_week"),
        "s3_single_feature_auc": lambda: fig_single_feature_auc(auc_df),
        "s3_error_code_crosstab": lambda: fig_error_code_crosstab(df),
        "s3_retry_count_by_outcome": lambda: fig_retry_count(df),
        "s3_duration_by_outcome": lambda: fig_duration(df),
        "s3_partial_bytes_ratio_by_outcome": lambda: fig_partial_bytes_ratio(df),
    }
    for c in CATEGORICAL_FEATURES:
        figs[f"s4_rate_{c}"] = lambda c=c: fig_categorical_rate(df, c)
    for c in NUMERIC_FEATURES:
        figs[f"s5_dist_{c}"] = lambda c=c: fig_numeric_distribution(df, c)
        figs[f"s5_rate_{c}"] = lambda c=c: fig_numeric_rate(df, c)
    for k in INTERACTIONS:
        figs[f"s6_{k}"] = lambda k=k: fig_interaction(df, k)
    figs["s7_odd_values"] = lambda: fig_outliers(df)
    figs["s8_tenant_rate"] = lambda: fig_tenant_rate(df)
    figs["s8_tenant_jobs"] = lambda: fig_tenant_jobs(df)
    figs["s8_tenant_stability"] = lambda: fig_tenant_stability(df)
    figs["s9_hour_x_dow"] = lambda: fig_hour_dow(df)
    for c in DRIFT_COLS:
        figs[f"s9_month_box_{c}"] = lambda c=c: fig_month_boxplot(df, c)
    figs["s10_spearman"] = lambda: fig_spearman(df)
    return figs


def decision_context(df: pd.DataFrame) -> dict[str, Any]:
    """Cost-matrix numbers that frame the EDA: baselines and whether any simple segment is 'safe' to not alert."""
    p = overall_rate(df)
    thr = alert_threshold()
    d = add_buckets(df)
    groups: dict[str, tuple[float, int]] = {}
    for c in CATEGORICAL_FEATURES + NUMERIC_FEATURES:
        tbl = numeric_rate_table(df, c)[0] if c in NUMERIC_FEATURES else rate_table(df, c)
        groups.update({f"{c}={i}": (float(r), int(n)) for i, r, n in zip(tbl.index, tbl["rate"], tbl["n"])})
    for key, (row, col, *_rest) in INTERACTIONS.items():
        rate, n = crosstab_rate(d, row, col)
        groups.update({f"{row}={r}&{col}={c}": (float(rate.loc[r, c]), int(n.loc[r, c]))
                       for r in rate.index for c in rate.columns if n.loc[r, c] >= MIN_CELL_N})
    lowest = min(groups, key=lambda g: groups[g][0])
    return {
        "alert_threshold": thr,
        "cost_always_alert_per_job": COST_FP * (1 - p),
        "cost_never_alert_per_job": COST_FN * p,
        "cost_always_review_per_job": float(COST_ABSTAIN),
        "n_groups_checked": len(groups),
        "lowest_group": lowest, "lowest_group_rate": groups[lowest][0], "lowest_group_n": groups[lowest][1],
        "n_groups_below_threshold": sum(r < thr for r, _ in groups.values()),
    }


def compute_summary(df: pd.DataFrame) -> dict[str, Any]:
    auc_df = single_feature_auc(df)
    ref = df[df[TS_COL] < TEST_START]
    cur = df[df[TS_COL] >= TEST_START]
    return {
        "decision_context": decision_context(df),
        "meta": {"data_path": str(DATA_PATH.relative_to(DATA_PATH.parents[1])), "seed": SEED,
                 "ref_period": REF_LABEL, "cur_period": CUR_LABEL, "test_start": TEST_START},
        "health": health_checks(df),
        "target": target_stats(df),
        "leakage": leakage_stats(df, auc_df),
        "categorical": {c: categorical_stats(df, c) for c in CATEGORICAL_FEATURES},
        "numeric": {c: numeric_stats(df, c) for c in NUMERIC_FEATURES},
        "interactions": interaction_stats(df),
        "outliers": {"groups": table_records(outlier_table(df)),
                     "point_masses": point_masses(df, ["size_mb", "dest_latency_ms", "queue_depth"])},
        "ood": {"bounds_full_train": ood_bounds(df, NUMERIC_FEATURES),
                "flag_rate_june_with_jan_may_bounds": ood_flag_rates(ref, cur, NUMERIC_FEATURES),
                "categories_seen": {c: sorted(map(str, df[c].unique())) for c in CATEGORICAL_FEATURES}},
        "tenants": tenant_stats(df),
        "time": time_stats(df),
        "correlations": correlation_stats(df),
    }


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else round(float(obj), 6)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def save_figures(df: pd.DataFrame, out_dir: Path = EDA_FIG_DIR) -> dict[str, str]:
    """Render every figure to PNG; returns name -> path relative to reports/ (for markdown links)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()
    paths = {}
    for name, make in all_figures(df).items():
        fig = make()
        path = out_dir / f"{name}.png"
        fig.savefig(path, dpi=DPI)
        plt.close(fig)
        paths[name] = path.relative_to(REPORTS_DIR).as_posix()
    return paths


def run() -> None:
    matplotlib.use("Agg")
    seed_everything()
    df = load_data()
    summary = to_jsonable(compute_summary(df))
    EDA_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    EDA_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    fig_paths = save_figures(df)
    from src.eda_report import write_report  # report text lives separately; it only reads the summary

    write_report(summary, fig_paths, df)
    print(f"wrote {len(fig_paths)} figures to {EDA_FIG_DIR.relative_to(REPORTS_DIR.parent)}")
    print(f"wrote {EDA_SUMMARY_PATH.relative_to(REPORTS_DIR.parent)} and {EDA_REPORT_PATH.relative_to(REPORTS_DIR.parent)}")


if __name__ == "__main__":
    run()
