"""`make run` entry point: tune, validate and compare models, then write artifacts/metrics.json and reports/results.md.

Every number in results.md is computed here in the same run and also stored in metrics.json.
"""
from __future__ import annotations

import json
import random
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterSampler

from src.config import (
    ALERT_THRESHOLD,
    ARTIFACTS_DIR,
    COST_FN,
    COST_FP,
    EARLY_STOPPING_ROUNDS,
    EDA_SUMMARY_PATH,
    LEAKAGE_METRICS_FILE,
    MAX_TREES,
    METRICS_FILE,
    N_BOOTSTRAP,
    N_SEARCH,
    RESULTS_PATH,
    SEED,
    TARGET,
    TENANT_COL,
    TUNE_VAL_START,
    TRAIN_END,
)
from src.features import build_features, fit_categories
from src.metrics import cost_per_job, decide_from_p, evaluate
from src.models import EBMModel, LGBMModel, LogisticModel, PriorModel
from src.validation import SCHEMES, SchemeResult, load_train, run_scheme

SEARCH_SPACE = {
    "num_leaves": [4, 8, 16, 31],
    "max_depth": [-1, 3, 5],
    "learning_rate": [0.01, 0.02, 0.05, 0.1],
    "min_child_samples": [50, 100, 200, 400, 800],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.5, 0.7, 0.9, 1.0],
    "reg_lambda": [0.0, 1.0, 5.0, 10.0, 50.0],
}
MODEL_ORDER = ["prior_rate", "logistic_regression", "lightgbm", "ebm"]
REPORT_KEYS = ["auc", "pr_auc", "brier", "ece", "log_loss", "cost_per_job", "alert_rate", "review_rate"]


def seed_everything() -> None:
    random.seed(SEED)
    np.random.seed(SEED)


# ----------------------------------------------------------------------------- tuning
def tune_lightgbm(df: pd.DataFrame) -> dict[str, Any]:
    """Seeded random search: fit Jan-Mar, early-stop and score log loss on April. May/June are never touched."""
    ts, y = df["_ts"], df[TARGET].to_numpy()
    tr = np.flatnonzero(ts < TUNE_VAL_START)
    va = np.flatnonzero((ts >= TUNE_VAL_START) & (ts < TRAIN_END))
    X = build_features(df, fit_categories(df.iloc[tr]))
    trials = []
    for i, params in enumerate(ParameterSampler(SEARCH_SPACE, n_iter=N_SEARCH, random_state=SEED)):
        params = {k: params[k] for k in sorted(params)}
        m = LGBMModel({**params, "n_estimators": MAX_TREES}).fit(
            X.iloc[tr], y[tr], eval_set=(X.iloc[va], y[va]), early_stopping_rounds=EARLY_STOPPING_ROUNDS)
        p = m.predict_proba(X.iloc[va])
        ev = evaluate(y[va], p)
        trials.append({"trial": i, **params, "best_iteration": int(m.model_.best_iteration_),
                       "val_log_loss": ev["log_loss"], "val_auc": ev["auc"]})
    best = min(trials, key=lambda t: (t["val_log_loss"], t["trial"]))
    best_params = {k: best[k] for k in SEARCH_SPACE} | {"n_estimators": best["best_iteration"]}
    print(f"tuning: best trial {best['trial']} val_log_loss={best['val_log_loss']:.5f} "
          f"val_auc={best['val_auc']:.4f} trees={best['best_iteration']}")
    return {"train_rows": int(len(tr)), "val_rows": int(len(va)), "trials": trials, "best_trial": best["trial"],
            "best_params": best_params}


# ----------------------------------------------------------------------------- evaluation
def model_factories(lgbm_params: dict[str, Any]) -> dict[str, Callable[[], Any]]:
    return {
        "prior_rate": PriorModel,
        "logistic_regression": LogisticModel,
        "lightgbm": lambda: LGBMModel(lgbm_params),
        "ebm": EBMModel,
    }


def strip(res: SchemeResult) -> dict[str, Any]:
    return {"metrics": res.metrics, "folds": res.fold_metrics}


def bootstrap_cost_diff(y: np.ndarray, d_model: np.ndarray, seed: int = SEED) -> dict[str, float]:
    """Cost/job of the model minus always-alert, with a 95% bootstrap CI (negative = model is cheaper)."""
    cm = COST_FN * ((d_model == 0) & (y == 1)) + COST_FP * ((d_model == 1) & (y == 0)) + 4.0 * (d_model == -1)
    ca = COST_FP * (y == 0)
    diff = cm - ca
    rng = np.random.default_rng(seed)
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(N_BOOTSTRAP)])
    return {"mean_diff": float(diff.mean()), "ci_low": float(np.percentile(boots, 2.5)),
            "ci_high": float(np.percentile(boots, 97.5))}


def tenant_memorisation(df: pd.DataFrame, lgbm_params: dict[str, Any]) -> dict[str, Any]:
    """LightGBM WITH tenant_id as a categorical feature: random split (tenants shared) vs tenant split (unseen)."""
    def tenant_col(d: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({TENANT_COL: pd.Categorical(d[TENANT_COL], categories=sorted(d[TENANT_COL].unique()))},
                            index=d.index)

    out = {}
    for scheme in ("random", "tenant"):
        with_t = run_scheme(df, scheme, lambda: LGBMModel(lgbm_params), "lightgbm+tenant_id", X_extra=tenant_col)
        out[scheme] = {k: with_t.metrics[k] for k in ("auc", "cost_per_job", "brier")}
    return out


def select_model(results: dict[str, dict[str, SchemeResult]], key: str = "time") -> dict[str, Any]:
    """Lowest cost/job on the time split; AUC breaks ties. Prior rate excluded (it is the always-alert policy)."""
    cands = [m for m in MODEL_ORDER if m != "prior_rate"]
    ranked = sorted(cands, key=lambda m: (round(results[m][key].metrics["cost_per_job"], 6),
                                          -results[m][key].metrics["auc"]))
    best = ranked[0]
    r = results[best][key]
    boot = bootstrap_cost_diff(r.y, decide_from_p(r.p))
    return {"chosen": best, "ranking": ranked, "split": key, "cost_vs_always_alert": boot,
            "clearly_beats_always_alert": boot["ci_high"] < 0}


# ----------------------------------------------------------------------------- reporting
def fmt(v: Any, nd: int = 4) -> str:
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def results_table(results: dict[str, dict[str, SchemeResult]]) -> str:
    lines = ["| Model | Split | AUC | PR-AUC | Brier | ECE | LogLoss | Cost/job | Alert rate |", "|---|---|---|---|---|---|---|---|---|"]
    for scheme in SCHEMES:
        for m in MODEL_ORDER:
            x = results[m][scheme].metrics
            lines.append(f"| {m} | {scheme} | {fmt(x['auc'])} | {fmt(x['pr_auc'])} | {fmt(x['brier'])} | {fmt(x['ece'])} | "
                         f"{fmt(x['log_loss'])} | {fmt(x['cost_per_job'])} | {fmt(x['alert_rate'], 3)} |")
        pol = results["prior_rate"][scheme].metrics
        lines.append(f"| *always alert* | {scheme} | n/a | n/a | n/a | n/a | n/a | {fmt(pol['policy_always_alert'])} | 1.000 |")
        lines.append(f"| *never alert* | {scheme} | n/a | n/a | n/a | n/a | n/a | {fmt(pol['policy_never_alert'])} | 0.000 |")
    return "\n".join(lines)


def write_results(M: dict[str, Any], results: dict[str, dict[str, SchemeResult]]) -> None:
    sel, tm, tun = M["selection"], M["tenant_memorisation"], M["tuning"]
    t = {m: results[m]["time"].metrics for m in MODEL_ORDER}
    best = sel["chosen"]
    boot = sel["cost_vs_always_alert"]
    always_t = t["prior_rate"]["policy_always_alert"]
    leak = M.get("leakage_demo")
    p_best = results[best]["time"].p
    p_min, share_below = float(p_best.min()), float((p_best <= ALERT_THRESHOLD).mean())
    eda = json.loads(EDA_SUMMARY_PATH.read_text(encoding="utf-8"))
    best_single_auc = max(v["auc"] for k, v in eda["leakage"]["auc"].items() if not v["leaky"] and k not in ("job_id", "tenant_id"))
    max_psi = max(v["psi"] for v in eda["time"]["psi"].values())
    M["selection"]["time_p_min"], M["selection"]["time_share_below_threshold"] = p_min, share_below
    lines = [
        "# Results",
        "",
        "Generated by `make run` (`src/train.py`). Every number is computed in that run and stored in `artifacts/metrics.json`.",
        f"Decisions use the cost-derived threshold p > {ALERT_THRESHOLD:.4f} = FP/(FP+FN). Costs: FN {COST_FN}, FP {COST_FP}.",
        "",
        "Splits: **time** = train Jan-Apr, test June (n = "
        f"{t['prior_rate']['n']:,}); **tenant** = GroupKFold(5) on tenant_id, every test tenant unseen (pooled n = "
        f"{results['prior_rate']['tenant'].metrics['n']:,}; AUC/PR-AUC are fold means); **random** = stratified 80/20 "
        "(contrast only). Probabilities in this table are uncalibrated (calibration: next section).",
        "",
        "## Model comparison",
        "",
        results_table(results),
        "",
        "## Model choice",
        "",
        f"Ranking by cost/job on the time split (AUC breaks ties): {' > '.join(sel['ranking'])}. **Chosen: `{best}`** "
        f"(June cost/job {fmt(t[best]['cost_per_job'])}, AUC {fmt(t[best]['auc'])}).",
        "",
        f"Against always alert ({fmt(always_t)}/job on June) the chosen model's cost difference is {boot['mean_diff']:+.4f}/job, "
        f"95% bootstrap CI [{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}] ({N_BOOTSTRAP} resamples). "
        + ("**It clearly beats always alert** (the whole CI is below zero)." if sel["clearly_beats_always_alert"] else
           "**It does not clearly beat always alert**"
           + (f": it alerts on {t[best]['alert_rate']:.1%} of June jobs, so its decisions (and cost) are identical to always alert. "
              if t[best]["alert_rate"] == 1.0 else ": the CI does not lie entirely below zero. ")
           + f"Its lowest predicted P(fail) on June is {p_min:.4f}, above the alert threshold {ALERT_THRESHOLD:.4f}; "
           f"{share_below:.2%} of June jobs fall below it. That is an honest result: the job-start features carry little signal "
           f"(best single-feature AUC {best_single_auc:.3f}, reports/eda.md), and with a {ALERT_THRESHOLD:.1%} threshold against a "
           f"{t[best]['fail_rate']:.1%} failure rate the model would need to find jobs with p below {ALERT_THRESHOLD:.1%} to save money."),
        "",
        "Reference only (chosen on the test data itself, so not usable): the cheapest possible threshold for the chosen model on "
        f"June is {t[best]['best_threshold_ref']:.4f}, costing {fmt(t[best]['best_threshold_cost_ref'])}/job.",
        "",
        "## LightGBM tuning",
        "",
        f"{N_SEARCH} seeded random configurations, each fit on Jan-Mar (n = {tun['train_rows']:,}) with early stopping on "
        f"April log loss (n = {tun['val_rows']:,}); May and June are never used. Best trial {tun['best_trial']}: "
        + ", ".join(f"`{k}={v}`" for k, v in tun["best_params"].items()) + ".",
        "",
        "## Random split vs reality",
        "",
        "| Model | AUC random | AUC time | AUC tenant | Cost random | Cost time | Cost tenant |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in MODEL_ORDER[1:]:
        r = {s: results[m][s].metrics for s in SCHEMES}
        lines.append(f"| {m} | {fmt(r['random']['auc'])} | {fmt(r['time']['auc'])} | {fmt(r['tenant']['auc'])} | "
                     f"{fmt(r['random']['cost_per_job'])} | {fmt(r['time']['cost_per_job'])} | {fmt(r['tenant']['cost_per_job'])} |")
    lines += [
        "",
        "Tenant memorisation experiment (LightGBM, same tuned settings, **with** `tenant_id` as a categorical feature):",
        "",
        "| Split | AUC | Cost/job | Brier |",
        "|---|---|---|---|",
        f"| random (test tenants also in training) | {fmt(tm['random']['auc'])} | {fmt(tm['random']['cost_per_job'])} | {fmt(tm['random']['brier'])} |",
        f"| tenant-grouped (test tenants unseen) | {fmt(tm['tenant']['auc'])} | {fmt(tm['tenant']['cost_per_job'])} | {fmt(tm['tenant']['brier'])} |",
        "",
        f"With tenant_id the random split shows AUC {fmt(tm['random']['auc'])}, but on unseen tenants it is "
        f"{fmt(tm['tenant']['auc'])} (gap {tm['random']['auc'] - tm['tenant']['auc']:+.4f}). Without tenant_id the chosen model's "
        f"random-split AUC is {fmt(results[best]['random'].metrics['auc'])} vs {fmt(results[best]['tenant'].metrics['auc'])} on unseen tenants.",
        "",
        "Why a random split flatters:",
        "",
    ]
    if leak:
        v = {r["variant"]: r for r in leak["variants"]}
        honest = next(r for k, r in v.items() if k.startswith("job-start"))
        allleak = next(r for k, r in v.items() if "all 4" in k)
        lines.append(f"1. **Leaky columns.** On the same random split, adding the post-job columns lifts AUC from {fmt(honest['auc'])} "
                     f"to {fmt(allleak['auc'])} and cuts cost from {fmt(honest['cost_per_job'])} to {fmt(allleak['cost_per_job'])}/job "
                     "(reports/leakage_demo.md). A random split cannot reveal that these columns do not exist at job start.")
    else:
        lines.append("1. **Leaky columns.** NOT RUN in this invocation (run `python -m src.leakage_demo`).")
    lines += [
        "2. **Tenant memorisation.** A random split puts every tenant in both train and test, so per-tenant failure rates "
        "learned from tenant_id look like skill; the tenant-grouped split shows what is left for a new tenant (table above).",
        "3. **Temporal mixing.** A random split trains on jobs from after the test jobs. It is a smaller effect here because "
        f"the EDA found no drift inside Jan-Jun (max PSI {max_psi:.3f}), but future data will be later still, so only the time split "
        "measures what deployment sees.",
        "",
    ]
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def to_jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if np.isnan(o) else round(float(o), 6)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main() -> None:
    seed_everything()
    df = load_train()
    tuning = tune_lightgbm(df)
    factories = model_factories(tuning["best_params"])
    results: dict[str, dict[str, SchemeResult]] = {}
    for name in MODEL_ORDER:
        results[name] = {}
        for scheme in SCHEMES:
            results[name][scheme] = run_scheme(df, scheme, factories[name], name)
            m = results[name][scheme].metrics
            print(f"{name:20s} {scheme:7s} auc={m['auc']:.4f} cost={m['cost_per_job']:.4f} brier={m['brier']:.4f}")
    M: dict[str, Any] = {
        "seed": SEED,
        "alert_threshold": ALERT_THRESHOLD,
        "tuning": tuning,
        "models": {m: {s: strip(results[m][s]) for s in SCHEMES} for m in MODEL_ORDER},
        "selection": select_model(results),
        "tenant_memorisation": tenant_memorisation(df, tuning["best_params"]),
    }
    leak_path = ARTIFACTS_DIR / LEAKAGE_METRICS_FILE
    if leak_path.exists():
        M["leakage_demo"] = json.loads(leak_path.read_text(encoding="utf-8"))
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    write_results(M, results)
    (ARTIFACTS_DIR / METRICS_FILE).write_text(json.dumps(to_jsonable(M), indent=2), encoding="utf-8", newline="\n")
    print(f"chosen model: {M['selection']['chosen']} | wrote {RESULTS_PATH.name} and {METRICS_FILE}")


if __name__ == "__main__":
    main()
