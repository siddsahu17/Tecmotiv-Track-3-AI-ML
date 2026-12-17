"""Requirement 9: batch predictions. `make predict INPUT=future.csv OUTPUT=pred.csv`.

The Predictor class is shared with the API (src/api.py), so CLI and API run exactly the same code:
build_features -> model -> calibrator -> OOD rules -> decision (-> reasons).
Output columns: job_id, p_fail, decision (1 alert, 0 ok, -1 review). Extra input columns are ignored;
unseen tenants/categories, missing values, bad timestamps and later dates never crash: they become -1.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    CALIBRATOR_FILE,
    CATEGORIES_FILE,
    ID_COL,
    MODEL_FILE,
    MODEL_INFO_FILE,
    MODEL_VERSION,
    TRAIN_STATS_FILE,
)
from src.decide import decide, ood_flags
from src.explain import build_reasons
from src.features import build_features


class Predictor:
    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR):
        self.model = joblib.load(artifacts_dir / MODEL_FILE)
        self.calibrator = joblib.load(artifacts_dir / CALIBRATOR_FILE)
        self.categories = json.loads((artifacts_dir / CATEGORIES_FILE).read_text(encoding="utf-8"))
        self.train_stats = json.loads((artifacts_dir / TRAIN_STATS_FILE).read_text(encoding="utf-8"))
        self.info = json.loads((artifacts_dir / MODEL_INFO_FILE).read_text(encoding="utf-8"))
        self.model_version = MODEL_VERSION

    def predict_frame(self, df: pd.DataFrame, with_reasons: bool = False) -> dict[str, Any]:
        """One vectorised pass over the whole frame (one predict_proba call)."""
        X = build_features(df, self.categories)
        p = self.calibrator.predict(self.model.predict_proba(X))
        flags = ood_flags(df, self.train_stats)
        out: dict[str, Any] = {"p_fail": np.round(p, 6), "decision": decide(p, flags), "flags": flags}
        if with_reasons:
            out["reasons"] = build_reasons(df, self.model, X, flags)
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch failure predictions for job-start data.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    df = pd.read_csv(args.input, dtype=str, keep_default_na=True)
    res = Predictor().predict_frame(df)
    job_id = df[ID_COL] if ID_COL in df.columns else pd.Series([None] * len(df))
    out = pd.DataFrame({"job_id": job_id.to_numpy(), "p_fail": res["p_fail"], "decision": res["decision"]})
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, lineterminator="\n")
    counts = out["decision"].value_counts().reindex([1, 0, -1], fill_value=0)
    print(f"wrote {len(out):,} rows to {args.output} | alert={counts[1]} ok={counts[0]} review={counts[-1]}")


if __name__ == "__main__":
    main()
