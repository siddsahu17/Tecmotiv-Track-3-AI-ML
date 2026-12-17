"""decisions.md Q3: what changes if the false-alarm cost doubles (FP 2 -> 4)?

Re-scores the June predictions of the validated model (chosen model, trained Jan-Apr, chosen calibrator from May)
under the original and the doubled FP cost. Writes reports/cost_sensitivity.md and artifacts/cost_sensitivity.json.
Run: python -m src.sensitivity   (part of `make run`)
"""
from __future__ import annotations

import json

import numpy as np

from src.calibration import CALIBRATORS
from src.config import ARTIFACTS_DIR, COST_ABSTAIN, COST_FN, COST_FP, METRICS_FILE, REPORTS_DIR, SEED, TARGET
from src.features import build_features, fit_categories
from src.train import model_factories
from src.validation import load_train, time_folds


def costs(y: np.ndarray, p: np.ndarray, fp: float, fn: float) -> dict[str, float]:
    thr = fp / (fp + fn)
    d = (p > thr).astype(int)
    model = float((fn * ((d == 0) & (y == 1)) + fp * ((d == 1) & (y == 0))).mean())
    return {"fp_cost": fp, "fn_cost": fn, "threshold": thr, "model_cost_per_job": model,
            "always_alert": float(fp * (y == 0).mean()), "never_alert": float(fn * (y == 1).mean()),
            "alert_rate": float(d.mean()), "missed_failures": int(((d == 0) & (y == 1)).sum()),
            "false_alarms": int(((d == 1) & (y == 0)).sum())}


def main() -> None:
    np.random.seed(SEED)
    M = json.loads((ARTIFACTS_DIR / METRICS_FILE).read_text(encoding="utf-8"))
    chosen = M["selection"]["chosen"]
    cal_name = M["calibration"][chosen]["chosen_calibrator"]
    df = load_train()
    f = time_folds(df)[0]
    y = df[TARGET].to_numpy()
    X = build_features(df, fit_categories(df.iloc[f.train]))
    model = model_factories(M["tuning"]["best_params"])[chosen]().fit(X.iloc[f.train], y[f.train])
    cal = CALIBRATORS[cal_name]().fit(model.predict_proba(X.iloc[f.calib]), y[f.calib])
    p = cal.predict(model.predict_proba(X.iloc[f.test]))
    yt = y[f.test]
    rows = [costs(yt, p, COST_FP, COST_FN), costs(yt, p, 2 * COST_FP, COST_FN)]
    out = {"model": chosen, "calibrator": cal_name, "n_june": int(len(yt)), "p_min": float(p.min()),
           "p_quantiles": {q: float(np.quantile(p, q)) for q in (0.05, 0.25, 0.5)}, "scenarios": rows,
           "review_cost": COST_ABSTAIN}
    (ARTIFACTS_DIR / "cost_sensitivity.json").write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    lines = ["# Cost sensitivity: false-alarm cost doubled (decisions.md Q3)", "",
             f"June test month (n = {len(yt):,}), model `{chosen}` trained Jan-Apr, calibrator `{cal_name}` (chosen on May). "
             f"Lowest predicted P(fail) on June: {p.min():.4f}; 5% / 25% / 50% quantiles: "
             + " / ".join(f"{v:.4f}" for v in out["p_quantiles"].values()) + ".", "",
             "| FP cost | FN cost | Threshold FP/(FP+FN) | Model cost/job | Always alert | Never alert | Alert rate | Missed failures | False alarms |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['fp_cost']:g} | {r['fn_cost']:g} | {r['threshold']:.4f} | {r['model_cost_per_job']:.4f} | "
                     f"{r['always_alert']:.4f} | {r['never_alert']:.4f} | {r['alert_rate']:.3f} | {r['missed_failures']:,} | "
                     f"{r['false_alarms']:,} |")
    base, dbl = rows
    gain = dbl["always_alert"] - dbl["model_cost_per_job"]
    lines += ["", f"With FP = {dbl['fp_cost']:g} the threshold rises to {dbl['threshold']:.4f}. The model then alerts on "
              f"{dbl['alert_rate']:.1%} of June jobs and costs {dbl['model_cost_per_job']:.4f}/job vs {dbl['always_alert']:.4f} for "
              f"always alert ({'a saving' if gain > 0 else 'an extra cost'} of {abs(gain):.4f}/job). At the real costs "
              f"(FP = {base['fp_cost']:g}) it alerts on {base['alert_rate']:.1%} and costs {base['model_cost_per_job']:.4f}/job "
              f"vs {base['always_alert']:.4f}. This re-scores test-month predictions under a different cost matrix; "
              "no model or threshold was chosen on June.", ""]
    (REPORTS_DIR / "cost_sensitivity.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
