"""Requirement 6: drift report for an UNLABELED batch vs the training data.

    python drift_report.py --train data/train.csv --batch new.csv --out reports/drift_new.md [--json]
    python drift_report.py --train data/train.csv --batch data/train.csv --time-split --out reports/drift_june.md

Per feature: PSI (10 quantile bins of the training data; per category for categoricals), KS statistic + p-value
(numerics), chi-square p-value (categoricals), unseen categories with counts, missing-rate change, share outside
the training [min, max]. Plus PSI of the model's predicted P(fail) when artifacts/ exists.
Flags: PSI < 0.1 stable, 0.1-0.25 moderate, > 0.25 major. With large samples KS / chi-square p-values are tiny
even for trivial shifts, so flags are based on PSI and unseen values; the tests are reported for context.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import (  # noqa: E402
    ARTIFACTS_DIR,
    CATEGORICAL,
    DRIFT_FIG_DIR,
    MODEL_FILE,
    NUMERIC,
    PSI_BINS,
    PSI_MAJOR,
    PSI_MODERATE,
    REPORTS_DIR,
    TENANT_COL,
    TEST_START,
    TS_COL,
)
from src.features import coerce_job_start  # noqa: E402

EPS = 1e-4
CAT_COLS = CATEGORICAL + [TENANT_COL]


def flagged(r: dict[str, Any]) -> bool:
    return (r["verdict"] in ("moderate", "major") or bool(r["unseen"]) or bool(r["outside_train_range"])
            or r["missing_batch"] > r["missing_ref"])


def verdict(psi: float) -> str:
    return "stable" if psi < PSI_MODERATE else "moderate" if psi < PSI_MAJOR else "major"


def psi_numeric(ref: np.ndarray, cur: np.ndarray) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, PSI_BINS + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(cur, edges)[0] / max(len(cur), 1)
    p, q = np.clip(p, EPS, None), np.clip(q, EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    cats = sorted(set(ref.dropna()) | set(cur.dropna()), key=str)
    p = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    q = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    p, q = np.clip(p, EPS, None), np.clip(q, EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def numeric_row(c: str, ref: pd.Series, cur: pd.Series) -> dict[str, Any]:
    r, b = ref.dropna().to_numpy(), cur.dropna().to_numpy()
    ks = ks_2samp(r, b) if len(b) else None
    psi = psi_numeric(r, b) if len(b) else float("nan")
    return {"feature": c, "type": "numeric", "psi": psi, "verdict": verdict(psi) if len(b) else "n/a",
            "ks_stat": float(ks.statistic) if ks else None, "ks_p": float(ks.pvalue) if ks else None, "chi2_p": None,
            "ref_mean": float(r.mean()), "batch_mean": float(b.mean()) if len(b) else None,
            "outside_train_range": float(((b < r.min()) | (b > r.max())).mean()) if len(b) else 0.0,
            "missing_ref": float(ref.isna().mean()), "missing_batch": float(cur.isna().mean()), "unseen": {}}


def categorical_row(c: str, ref: pd.Series, cur: pd.Series) -> dict[str, Any]:
    known = set(ref.dropna())
    unseen = cur[cur.notna() & ~cur.isin(known)].value_counts()
    cats = sorted(set(ref.dropna()) | set(cur.dropna()), key=str)
    table = np.vstack([ref.value_counts().reindex(cats, fill_value=0), cur.value_counts().reindex(cats, fill_value=0)])
    table = table[:, table.sum(axis=0) > 0]
    chi_p = float(chi2_contingency(table)[1]) if table.shape[1] > 1 and cur.notna().any() else None
    psi = psi_categorical(ref, cur)
    return {"feature": c, "type": "categorical", "psi": psi, "verdict": verdict(psi), "ks_stat": None, "ks_p": None,
            "chi2_p": chi_p, "ref_mean": None, "batch_mean": None, "outside_train_range": None,
            "missing_ref": float(ref.isna().mean()), "missing_batch": float(cur.isna().mean()),
            "unseen": {str(k): int(v) for k, v in unseen.items()}}


def prediction_drift(ref_raw: pd.DataFrame, cur_raw: pd.DataFrame) -> dict[str, Any] | None:
    if not (ARTIFACTS_DIR / MODEL_FILE).exists():
        return None
    from src.predict import Predictor

    pr = Predictor()
    a, b = pr.predict_frame(ref_raw), pr.predict_frame(cur_raw)
    psi = psi_numeric(a["p_fail"], b["p_fail"])
    return {"psi": psi, "verdict": verdict(psi), "ref_mean_p": float(np.mean(a["p_fail"])),
            "batch_mean_p": float(np.mean(b["p_fail"])), "batch_review_share": float(np.mean(b["decision"] == -1)),
            "batch_alert_share": float(np.mean(b["decision"] == 1)), "ref_review_share": float(np.mean(a["decision"] == -1))}


def overlay_png(name: str, row: dict[str, Any], ref: pd.Series, cur: pd.Series) -> str:
    DRIFT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    c = row["feature"]
    if row["type"] == "numeric":
        r, b = ref.dropna(), cur.dropna()
        bins = np.linspace(min(r.min(), b.min()), max(r.max(), b.max()), 41)
        for s, color, lab in [(r, "#7f8c8d", f"train (n={len(r):,})"), (b, "#c0392b", f"batch (n={len(b):,})")]:
            ax.hist(s, bins=bins, weights=np.full(len(s), 1 / len(s)), histtype="stepfilled", alpha=0.35, color=color, label=lab)
        ax.set_xlabel(c)
    else:
        cats = sorted(set(ref.dropna()) | set(cur.dropna()), key=str)
        p = ref.value_counts(normalize=True).reindex(cats, fill_value=0)
        q = cur.value_counts(normalize=True).reindex(cats, fill_value=0)
        x = np.arange(len(cats))
        ax.bar(x - 0.2, p, 0.4, color="#7f8c8d", label=f"train (n={ref.notna().sum():,})")
        ax.bar(x + 0.2, q, 0.4, color="#c0392b", label=f"batch (n={cur.notna().sum():,})")
        ax.set_xticks(x, cats, rotation=45, ha="right", fontsize=7)
        ax.set_xlabel(c)
    ax.set_ylabel("share of rows")
    ax.set_title(f"{c}: PSI {row['psi']:.3f} ({row['verdict']})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = DRIFT_FIG_DIR / f"{name}_{c}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path.relative_to(REPORTS_DIR).as_posix()


def plain_words(rows: list[dict[str, Any]], pred: dict[str, Any] | None, n_batch: int) -> list[str]:
    out = []
    moved = [r for r in rows if r["verdict"] in ("moderate", "major")]
    unseen = [r for r in rows if r["unseen"]]
    if not moved and not unseen:
        out.append("No feature moved: every PSI is below 0.1 and no unseen category values appeared.")
    for r in moved:
        if r["type"] == "numeric":
            out.append(f"**{r['feature']}** shifted ({r['verdict']}, PSI {r['psi']:.3f}): mean {r['ref_mean']:.4g} in training vs "
                       f"{r['batch_mean']:.4g} in the batch; {r['outside_train_range']:.1%} of batch values are outside the training range.")
        else:
            out.append(f"**{r['feature']}** mix changed ({r['verdict']}, PSI {r['psi']:.3f}).")
    for r in unseen:
        total = sum(r["unseen"].values())
        out.append(f"**{r['feature']}** has {total} row(s) ({total / n_batch:.1%}) with values never seen in training: "
                   + ", ".join(f"`{k}` x{v}" for k, v in list(r["unseen"].items())[:10]) + ". These rows get decision -1 (review).")
    for r in rows:
        if r["type"] == "numeric" and r["verdict"] == "stable" and r["outside_train_range"]:
            out.append(f"**{r['feature']}**: {r['outside_train_range']:.2%} of batch values are outside the training range "
                       "(PSI still stable). These rows get decision -1 (review).")
    miss = [r for r in rows if r["missing_batch"] > r["missing_ref"]]
    for r in miss:
        out.append(f"**{r['feature']}** missing rate rose from {r['missing_ref']:.2%} to {r['missing_batch']:.2%}; "
                   "those rows get decision -1 (review).")
    if pred:
        out.append(f"Model output: mean P(fail) {pred['ref_mean_p']:.4f} (train) vs {pred['batch_mean_p']:.4f} (batch), PSI "
                   f"{pred['psi']:.3f} ({pred['verdict']}); {pred['batch_review_share']:.1%} of batch rows go to review and "
                   f"{pred['batch_alert_share']:.1%} are alerts.")
    else:
        out.append("Model-output drift: NOT RUN (no artifacts/ found; run `make run` first).")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", required=True)
    ap.add_argument("--batch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", action="store_true", help="also write the numbers as JSON next to the .md")
    ap.add_argument("--time-split", action="store_true",
                    help=f"reference = train rows before {TEST_START}, batch = batch rows from {TEST_START} on")
    args = ap.parse_args()

    ref_raw = pd.read_csv(args.train, dtype=str)
    cur_raw = pd.read_csv(args.batch, dtype=str)
    if args.time_split:
        ref_raw = ref_raw[pd.to_datetime(ref_raw[TS_COL], errors="coerce") < TEST_START]
        cur_raw = cur_raw[pd.to_datetime(cur_raw[TS_COL], errors="coerce") >= TEST_START]
    ref, cur = coerce_job_start(ref_raw), coerce_job_start(cur_raw)
    name = Path(args.out).stem

    rows = [numeric_row(c, ref[c], cur[c]) for c in NUMERIC] + [categorical_row(c, ref[c], cur[c]) for c in CAT_COLS]
    rows.sort(key=lambda r: -(r["psi"] if not np.isnan(r["psi"]) else -1))
    pred = prediction_drift(ref_raw, cur_raw)
    bad_ts = float(cur[TS_COL].isna().mean())

    for old in DRIFT_FIG_DIR.glob(f"{name}_*.png") if DRIFT_FIG_DIR.exists() else []:
        old.unlink()
    figs = {r["feature"]: overlay_png(name, r, ref[r["feature"]], cur[r["feature"]])
            for r in rows if flagged(r)}

    def f(v: Any, nd: int = 4) -> str:
        return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.2e}" if isinstance(v, float) and 0 < v < 1e-4 else f"{v:.{nd}f}")

    n_flag = sum(flagged(r) for r in rows)
    md = [f"# Drift report: {name}", "",
          f"Reference: `{args.train}`" + (f" rows before {TEST_START}" if args.time_split else "") + f" (n = {len(ref):,}). "
          f"Batch: `{args.batch}`" + (f" rows from {TEST_START}" if args.time_split else "") + f" (n = {len(cur):,}). "
          f"Batch timestamps: {cur[TS_COL].min()} to {cur[TS_COL].max()}; {bad_ts:.2%} unparseable.", "",
          f"**Summary: {n_flag} of {len(rows)} features flagged** (PSI >= {PSI_MODERATE}, unseen values, values outside the training range, or more missing values)."
          + (f" Model output PSI: {pred['psi']:.3f} ({pred['verdict']})." if pred else ""), "",
          "| Feature | Type | PSI | Verdict | KS stat | KS p | Chi-square p | Unseen values | Missing train -> batch | Outside train range |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['feature']} | {r['type']} | {f(r['psi'])} | {r['verdict']} | {f(r['ks_stat'])} | {f(r['ks_p'])} | "
                  f"{f(r['chi2_p'])} | {sum(r['unseen'].values()) if r['unseen'] else 0} | "
                  f"{r['missing_ref']:.2%} -> {r['missing_batch']:.2%} | "
                  f"{'-' if r['outside_train_range'] is None else format(r['outside_train_range'], '.2%')} |")
    if pred:
        md += ["", "| Model output | PSI | Verdict | Mean P(fail) train -> batch | Review share train -> batch | Alert share (batch) |",
               "|---|---|---|---|---|---|",
               f"| predicted P(fail) | {pred['psi']:.4f} | {pred['verdict']} | {pred['ref_mean_p']:.4f} -> {pred['batch_mean_p']:.4f} | "
               f"{pred['ref_review_share']:.2%} -> {pred['batch_review_share']:.2%} | {pred['batch_alert_share']:.2%} |"]
    md += ["", "## What moved, in plain words", ""] + [f"- {s}" for s in plain_words(rows, pred, len(cur))]
    if figs:
        md += ["", "## Flagged features", ""] + [f"![{k}]({v})\n" for k, v in figs.items()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    if args.json:
        out.with_suffix(".json").write_text(json.dumps({"features": rows, "prediction": pred, "n_ref": len(ref),
                                                        "n_batch": len(cur)}, indent=2, default=float),
                                            encoding="utf-8", newline="\n")
    print(f"wrote {out} | flagged {n_flag}/{len(rows)} features" + (f" | prediction PSI {pred['psi']:.3f}" if pred else ""))


if __name__ == "__main__":
    main()
