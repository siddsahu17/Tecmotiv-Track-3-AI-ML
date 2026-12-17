"""Metrics and the ONE evaluate() function used by every split, model and policy."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from src.config import ALERT_THRESHOLD, COST_ABSTAIN, COST_FN, COST_FP, ECE_BINS

EPS = 1e-6


def decide_from_p(p: np.ndarray, threshold: float = ALERT_THRESHOLD) -> np.ndarray:
    """1 = alert, 0 = ok. (Review, -1, is added by src/decide.py for out-of-distribution rows.)"""
    return (np.asarray(p) > threshold).astype(int)


def cost_per_job(y: np.ndarray, decision: np.ndarray) -> float:
    """Average cost: FN=20 (ok but failed), FP=2 (alert but succeeded), review=4 (any outcome)."""
    y, d = np.asarray(y), np.asarray(decision)
    cost = COST_FN * ((d == 0) & (y == 1)) + COST_FP * ((d == 1) & (y == 0)) + COST_ABSTAIN * (d == -1)
    return float(cost.mean())


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = ECE_BINS) -> float:
    """Expected calibration error with equal-width bins on [0, 1]."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(p[m].mean() - y[m].mean())
    return float(total / len(y))


def best_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Empirically cheapest threshold on THIS data (reference only: choosing it on test data would be leakage)."""
    grid = np.linspace(0, 1, 401)
    costs = [cost_per_job(y, decide_from_p(p, t)) for t in grid]
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i])


def evaluate(y: np.ndarray, p: np.ndarray, decision: np.ndarray | None = None) -> dict[str, Any]:
    """All metrics for one set of predictions. `decision` defaults to the cost-derived threshold rule."""
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    d = decide_from_p(p) if decision is None else np.asarray(decision)
    one_class = len(np.unique(y)) < 2
    thr, thr_cost = best_threshold(y, p)
    return {
        "n": int(len(y)),
        "fail_rate": float(y.mean()),
        "auc": float("nan") if one_class else float(roc_auc_score(y, p)),
        "pr_auc": float("nan") if one_class else float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "ece": ece(y, p),
        "cost_per_job": cost_per_job(y, d),
        "alert_rate": float((d == 1).mean()),
        "review_rate": float((d == -1).mean()),
        "best_threshold_ref": thr,
        "best_threshold_cost_ref": thr_cost,
    }


def policy_costs(y: np.ndarray) -> dict[str, float]:
    """The two trivial policies every result is compared with."""
    y = np.asarray(y)
    return {"always_alert": cost_per_job(y, np.ones_like(y)), "never_alert": cost_per_job(y, np.zeros_like(y))}
