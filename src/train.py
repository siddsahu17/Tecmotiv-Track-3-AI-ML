"""`make run` entry point: tune, validate and compare models, then write artifacts/metrics.json and reports/results.md.

Every number in results.md is computed here in the same run and also stored in metrics.json.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterSampler

from src.config import (
    ALERT_THRESHOLD,
    ARTIFACTS_DIR,
    CALIB_END,
    CALIBRATOR_FILE,
    CATEGORIES_FILE,
    MODEL_FILE,
    MODEL_INFO_FILE,
    MODEL_VERSION,
    OOD_BOUNDS,
    TRAIN_STATS_FILE,
    CALIBRATION_MIN_SE,
    COST_ABSTAIN,
    COST_FN,
    COST_FP,
    EARLY_STOPPING_ROUNDS,
    EDA_SUMMARY_PATH,
    LEAKAGE_METRICS_FILE,
    MAX_TREES,
    METRICS_FILE,
    N_BOOTSTRAP,
    N_SEARCH,
    RELIABILITY_PLOT_PATH,
    RESULTS_PATH,
    SEED,
    TARGET,
    TENANT_COL,
    TUNE_VAL_START,
    TRAIN_END,
)
from src.features import MODEL_FEATURES, build_features, fit_categories
from src.metrics import cost_per_job, decide_from_p, evaluate
from src.models import EBMModel, LGBMModel, LogisticModel, PriorModel
from src.decide import compute_train_stats, decide, ood_flags
from src.calibration import CALIBRATORS, choose_calibrator, reliability_plot
from src.validation import SCHEMES, SchemeResult, load_train, run_scheme, tenant_folds, time_folds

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


# ----------------------------------------------------------------------------- calibration (requirement 4)
def time_split_predictions(df: pd.DataFrame, make_model: Callable[[], Any]) -> dict[str, np.ndarray]:
    """Fit on Jan-Apr; predict May (calibration slice) and June (test)."""
    fold = time_folds(df)[0]
    y = df[TARGET].to_numpy()
    X = build_features(df, fit_categories(df.iloc[fold.train]))
    model = make_model().fit(X.iloc[fold.train], y[fold.train])
    return {"p_cal": model.predict_proba(X.iloc[fold.calib]), "y_cal": y[fold.calib],
            "p_test": model.predict_proba(X.iloc[fold.test]), "y_test": y[fold.test]}


def calibration_study(df: pd.DataFrame, factories: dict[str, Callable[[], Any]], models: list[str]
                      ) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """Per model: choose the calibrator by 5-fold CV Brier INSIDE May (June untouched), then report June for all."""
    out, curves = {}, {}
    for name in models:
        pr = time_split_predictions(df, factories[name])
        sel = choose_calibrator(pr["p_cal"], pr["y_cal"])
        cv, chosen = {c: v["cv_brier"] for c, v in sel["stats"].items()}, sel["chosen"]
        june, curves[name] = {}, {}
        for c in CALIBRATORS:
            pc = CALIBRATORS[c]().fit(pr["p_cal"], pr["y_cal"]).predict(pr["p_test"])
            june[c] = evaluate(pr["y_test"], pc)
            curves[name]["uncalibrated" if c == "none" else c] = pc
        out[name] = {"may_cv_brier": cv, "may_cv": sel["stats"], "chosen_calibrator": chosen, "june": june,
                     "n_calib": int(len(pr["y_cal"])), "n_test": int(len(pr["y_test"]))}
        curves[name]["_y"] = pr["y_test"]
        print(f"calibration {name}: May CV Brier {cv} -> {chosen}; June Brier "
              + ", ".join(f"{c}={june[c]['brier']:.5f}" for c in CALIBRATORS))
    return out, curves


# ----------------------------------------------------------------------------- review rule (requirement 5)
def _review_summary(y: np.ndarray, p: np.ndarray, flags: list) -> dict[str, Any]:
    with_rule = evaluate(y, p, decide(p, flags))
    without = evaluate(y, p)
    first = Counter(f[0]["rule"] for f in flags if f)
    return {"n": int(len(y)), "review_rate": with_rule["review_rate"], "cost_with_rule": with_rule["cost_per_job"],
            "cost_without_rule": without["cost_per_job"], "alert_rate_with_rule": with_rule["alert_rate"],
            "first_rule_counts": dict(sorted(first.items()))}


def review_study(df: pd.DataFrame, results: dict[str, dict[str, SchemeResult]], chosen: str,
                 june_p_calibrated: np.ndarray) -> dict[str, Any]:
    """Share of jobs the OOD rules send to review, and the expected-cost impact, on June and on unseen-tenant folds."""
    y = df[TARGET].to_numpy()
    tf = time_folds(df)[0]
    stats = compute_train_stats(df.iloc[tf.train])
    out = {"time_june": _review_summary(y[tf.test], june_p_calibrated, ood_flags(df.iloc[tf.test], stats))}
    tenant_res = results[chosen]["tenant"]
    for flag in (True, False):
        flags = []
        for fold in tenant_folds(df):
            flags += ood_flags(df.iloc[fold.test], compute_train_stats(df.iloc[fold.train]), review_on_unseen_tenant=flag)
        out[f"tenant_folds_unseen_tenant_rule_{'on' if flag else 'off'}"] = _review_summary(tenant_res.y, tenant_res.p, flags)
    for k, v in out.items():
        print(f"review {k}: share={v['review_rate']:.4f} cost with={v['cost_with_rule']:.4f} without={v['cost_without_rule']:.4f}")
    return out


# ----------------------------------------------------------------------------- final artifacts (requirement 9)
def fit_final(df: pd.DataFrame, factories: dict[str, Callable[[], Any]], chosen: str, calibrator: str,
              lgbm_params: dict[str, Any]) -> dict[str, Any]:
    """Retrain the chosen model on Jan-May, fit the chosen calibrator on June, save everything predict/api need.

    The metrics reported in results.md come from the validated protocol (train Jan-Apr, calibrate May, test June);
    this final fit only uses one more month of data for the shipped model (decisions.md, stand-ins).
    """
    ts, y = df["_ts"], df[TARGET].to_numpy()
    fit_idx = np.flatnonzero(ts < CALIB_END)
    cal_idx = np.flatnonzero(ts >= CALIB_END)
    cats = fit_categories(df.iloc[fit_idx])
    X = build_features(df, cats)
    model = factories[chosen]().fit(X.iloc[fit_idx], y[fit_idx])
    cal = CALIBRATORS[calibrator]().fit(model.predict_proba(X.iloc[cal_idx]), y[cal_idx])
    stats = compute_train_stats(df.iloc[fit_idx])
    info = {
        "model_version": MODEL_VERSION, "model_type": chosen, "calibrator": calibrator,
        "trained_on": {"from": str(ts.iloc[fit_idx].min()), "to": str(ts.iloc[fit_idx].max()), "n": int(len(fit_idx))},
        "calibrated_on": {"from": str(ts.iloc[cal_idx].min()), "to": str(ts.iloc[cal_idx].max()), "n": int(len(cal_idx))},
        "features": MODEL_FEATURES, "alert_threshold": ALERT_THRESHOLD, "ood_bounds": OOD_BOUNDS,
        "review_on_unseen_tenant_default": True, "seed": SEED,
        "lightgbm_params": lgbm_params if chosen == "lightgbm" else None,
        "explanations": "log-odds contributions of the uncalibrated model (src/explain.py)",
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ARTIFACTS_DIR / MODEL_FILE)
    joblib.dump(cal, ARTIFACTS_DIR / CALIBRATOR_FILE)
    for fname, obj in [(CATEGORIES_FILE, cats), (TRAIN_STATS_FILE, stats), (MODEL_INFO_FILE, info)]:
        (ARTIFACTS_DIR / fname).write_text(json.dumps(to_jsonable(obj), indent=2), encoding="utf-8", newline="\n")
    print(f"final model: {chosen} + {calibrator}, trained on {len(fit_idx):,} Jan-May jobs, calibrated on {len(cal_idx):,} June jobs")
    return info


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
        *calibration_section(M),
        *review_section(M),
        *final_section(M),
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


def calibration_section(M: dict[str, Any]) -> list[str]:
    cal = M["calibration"]
    lines = ["## Calibration (requirement 4)", "",
             "Each model is trained on Jan-Apr; calibrators are fitted on its May predictions and scored on June. "
             "The method is chosen inside May with 5-fold cross-validation: the calibrator with the lowest out-of-fold Brier is used "
             f"only if it beats 'none' by more than {CALIBRATION_MIN_SE:g} standard errors of the paired per-job difference; "
             "otherwise no calibration is applied.", "",
             "| Model | Method | May CV Brier | May CV gain vs none (SE) | May CV cost/job | June Brier | June ECE | June LogLoss | June AUC | June cost/job | June alert rate |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, c in cal.items():
        for meth in CALIBRATORS:
            j = c["june"][meth]
            star = " (chosen)" if meth == c["chosen_calibrator"] else ""
            mc = c["may_cv"][meth]
            lines.append(f"| {m} | {meth}{star} | {fmt(mc['cv_brier'], 5)} | {mc['improvement_vs_none']:+.5f} ({mc['se']:.5f}) | "
                         f"{fmt(mc['cv_cost'])} | {fmt(j['brier'], 5)} | {fmt(j['ece'])} | "
                         f"{fmt(j['log_loss'])} | {fmt(j['auc'])} | {fmt(j['cost_per_job'])} | {fmt(j['alert_rate'], 3)} |")
    lines.append("")
    for m, c in cal.items():
        none_, ch = c["june"]["none"], c["june"][c["chosen_calibrator"]]
        db, de = ch["brier"] - none_["brier"], ch["ece"] - none_["ece"]
        verdict = ("did not help" if c["chosen_calibrator"] == "none" or db >= 0 else
                   "helped" if de < 0 else "lowered Brier but not ECE")
        lines.append(f"- **{m}**: chosen method `{c['chosen_calibrator']}`; on June Brier {none_['brier']:.5f} -> {ch['brier']:.5f} "
                     f"({db:+.5f}), ECE {none_['ece']:.4f} -> {ch['ece']:.4f} ({de:+.4f}). Calibration {verdict}.")
    lines += ["", "Rule history: the first version picked the lowest May CV Brier with no margin. For EBM that was isotonic "
              "(May gain below one standard error), and on June isotonic was worse than no calibration in both Brier and cost, because "
              "it pushes some jobs just under the alert threshold while they still fail more often than the threshold. The "
              f"{CALIBRATION_MIN_SE:g}-SE margin was added after seeing that June result, so June is not a fully untouched test of "
              "the calibrator choice (logged in decisions.md, AI log).", "",
              f"![Reliability diagram](reliability.png)", "",
              "The orange dotted line is the alert threshold: calibration matters most there, because it decides alert vs ok.", ""]
    return lines


def review_section(M: dict[str, Any]) -> list[str]:
    R = M["review"]
    labels = {"time_june": "June test (rules fitted on Jan-Apr)",
              "tenant_folds_unseen_tenant_rule_on": "Tenant folds, unseen-tenant rule ON (default)",
              "tenant_folds_unseen_tenant_rule_off": "Tenant folds, unseen-tenant rule OFF"}
    lines = ["## Decision rule and review (requirement 5)", "",
             f"Alert if calibrated p_fail > FP/(FP+FN) = {COST_FP}/({COST_FP}+{COST_FN}) = {ALERT_THRESHOLD:.4f}; "
             f"review (-1) if any out-of-distribution rule fires (src/decide.py). Review costs {COST_ABSTAIN} per job, "
             "more than any alert, so it only pays off when the probability cannot be trusted. Derivation: decisions.md Q3/Q4.", "",
             "| Evaluation | n | Review share | Cost/job with review rule | Cost/job without | Rules that fired first |",
             "|---|---|---|---|---|---|"]
    for k, v in R.items():
        rules = ", ".join(f"{r} {n:,}" for r, n in v["first_rule_counts"].items()) or "none"
        lines.append(f"| {labels[k]} | {v['n']:,} | {v['review_rate']:.2%} | {v['cost_with_rule']:.4f} | "
                     f"{v['cost_without_rule']:.4f} | {rules} |")
    on, off = R["tenant_folds_unseen_tenant_rule_on"], R["tenant_folds_unseen_tenant_rule_off"]
    lines += ["", f"On the tenant-grouped folds every test tenant is new by construction, so the brief's unseen-tenant rule sends "
              f"{on['review_rate']:.1%} of jobs to review and costs {on['cost_with_rule']:.4f}/job, against {off['cost_with_rule']:.4f}/job "
              "with that rule switched off (`REVIEW_ON_UNSEEN_TENANT=false`). The model does not use tenant_id; its AUC on unseen "
              f"tenants (tenant folds, {M['models'][M['selection']['chosen']]['tenant']['metrics']['auc']:.4f}) is close to its AUC "
              f"when every test tenant is known (random split, {M['models'][M['selection']['chosen']]['random']['metrics']['auc']:.4f}), "
              "so the rule buys caution, not accuracy. It stays ON by default because the brief requires it; the trade-off is discussed "
              "in decisions.md Q4.", ""]
    return lines


def final_section(M: dict[str, Any]) -> list[str]:
    f = M["final_model"]
    return ["## Shipped model", "",
            f"`{f['model_type']}` + `{f['calibrator']}` calibration, version {f['model_version']}. Trained on "
            f"{f['trained_on']['n']:,} jobs ({f['trained_on']['from']} to {f['trained_on']['to']}), calibrated on "
            f"{f['calibrated_on']['n']:,} June jobs. The test numbers above come from the validated Jan-Apr / May / June protocol; "
            "the shipped model is the same configuration refitted with May included (decisions.md, stand-ins). "
            "Artifacts: `artifacts/` (model, calibrator, categories, train_stats.json, model_info.json).", ""]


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
    chosen = M["selection"]["chosen"]
    cal_models = list(dict.fromkeys([chosen, "logistic_regression"]))
    M["calibration"], curves = calibration_study(df, factories, cal_models)
    cv = curves[chosen]
    y_june = cv.pop("_y")
    best_cal = M["calibration"][chosen]["chosen_calibrator"]
    M["review"] = review_study(df, results, chosen, cv["uncalibrated" if best_cal == "none" else best_cal])
    reliability_plot(y_june, cv, ALERT_THRESHOLD, f"Reliability on June: {chosen} (trained Jan-Apr, calibrated on May)",
                     RELIABILITY_PLOT_PATH)
    leak_path = ARTIFACTS_DIR / LEAKAGE_METRICS_FILE
    if leak_path.exists():
        M["leakage_demo"] = json.loads(leak_path.read_text(encoding="utf-8"))
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    M["final_model"] = fit_final(df, factories, chosen, best_cal, tuning["best_params"])
    write_results(M, results)
    (ARTIFACTS_DIR / METRICS_FILE).write_text(json.dumps(to_jsonable(M), indent=2), encoding="utf-8", newline="\n")
    print(f"chosen model: {M['selection']['chosen']} | wrote {RESULTS_PATH.name} and {METRICS_FILE}")


if __name__ == "__main__":
    main()
