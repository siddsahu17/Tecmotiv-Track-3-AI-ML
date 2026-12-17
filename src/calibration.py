"""Requirement 4: probability calibration (fitted on a LATER slice than training: May for the Jan-Apr model)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

from src.config import CALIBRATION_MIN_SE, ECE_BINS, SEED
from src.metrics import cost_per_job, decide_from_p

EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


class IdentityCalibrator:
    name = "none"

    def fit(self, p: np.ndarray, y: np.ndarray) -> "IdentityCalibrator":
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(p, float), EPS, 1 - EPS)


class IsotonicCalibrator:
    name = "isotonic"

    def fit(self, p: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        self.iso_ = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return np.clip(self.iso_.predict(np.asarray(p, float)), EPS, 1 - EPS)


class SigmoidCalibrator:
    """Platt scaling on the logit of the model probability."""

    name = "sigmoid"

    def fit(self, p: np.ndarray, y: np.ndarray) -> "SigmoidCalibrator":
        self.lr_ = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p), y)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return np.clip(self.lr_.predict_proba(_logit(p))[:, 1], EPS, 1 - EPS)


CALIBRATORS = {c.name: c for c in (IdentityCalibrator, IsotonicCalibrator, SigmoidCalibrator)}


def cv_predictions(name: str, p: np.ndarray, y: np.ndarray, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold calibrated probabilities inside the calibration slice (June is never used)."""
    out = np.empty(len(p))
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=SEED).split(p.reshape(-1, 1), y):
        out[te] = CALIBRATORS[name]().fit(p[tr], y[tr]).predict(p[te])
    return out


def choose_calibrator(p: np.ndarray, y: np.ndarray, min_se: float = CALIBRATION_MIN_SE) -> dict:
    """Pick the calibrator with the lowest out-of-fold Brier, but only if it beats 'none' by more than
    `min_se` standard errors of the paired per-job squared-error difference; otherwise keep 'none'."""
    oof = {c: cv_predictions(c, p, y) for c in CALIBRATORS}
    sq = {c: (oof[c] - y) ** 2 for c in CALIBRATORS}
    stats = {}
    for c in CALIBRATORS:
        d = sq[c] - sq["none"]
        se = float(d.std(ddof=1) / np.sqrt(len(d))) if c != "none" else 0.0
        stats[c] = {"cv_brier": float(brier_score_loss(y, oof[c])), "improvement_vs_none": float(-d.mean()),
                    "se": se, "cv_cost": cost_per_job(y, decide_from_p(oof[c]))}
    ok = [c for c in CALIBRATORS if c != "none" and stats[c]["improvement_vs_none"] > min_se * stats[c]["se"]]
    chosen = min(ok, key=lambda c: stats[c]["cv_brier"]) if ok else "none"
    return {"chosen": chosen, "stats": stats}


def reliability_plot(y: np.ndarray, curves: dict[str, np.ndarray], threshold: float, title: str, path) -> None:
    """Reliability diagram (equal-width bins) with a histogram of predicted probabilities underneath."""
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(8, 8), dpi=120, sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    edges = np.linspace(0, 1, ECE_BINS + 1)
    styles = {"uncalibrated": ("#7f8c8d", "o"), "isotonic": ("#c0392b", "s"), "sigmoid": ("#2e86c1", "^")}
    hi = max(float(np.max(p)) for p in curves.values())
    for name, p in curves.items():
        color, marker = styles.get(name, ("black", "x"))
        idx = np.minimum((p * ECE_BINS).astype(int), ECE_BINS - 1)
        xs, ys = [], []
        for b in range(ECE_BINS):
            m = idx == b
            if m.sum() >= 20:  # skip near-empty bins (noise)
                xs.append(p[m].mean())
                ys.append(y[m].mean())
        ax.plot(xs, ys, marker=marker, color=color, label=name)
        axh.hist(p, bins=np.linspace(0, 1, 101), histtype="step", color=color, lw=1.4, label=name)
    lim = min(1.0, hi * 1.15 + 0.02)
    ax.plot([0, lim], [0, lim], ls="--", color="black", lw=1, label="perfect calibration")
    for a in (ax, axh):
        a.axvline(threshold, color="#e67e22", ls=":", lw=2, label=f"alert threshold {threshold:.3f}" if a is ax else None)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_ylabel("observed failure rate (bins with >= 20 jobs)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left")
    axh.set_xlabel("predicted P(fail)")
    axh.set_ylabel("jobs")
    axh.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
