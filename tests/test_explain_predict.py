"""Explanations are faithful, and the batch CLI never crashes on unseen / malformed input."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.config import ARTIFACTS_DIR, FIXTURES_DIR, ROOT
from src.explain import raw_contributions
from src.features import build_features
from src.models import LGBMModel
from src.predict import Predictor


@pytest.fixture(scope="module")
def predictor() -> Predictor:
    return Predictor(ARTIFACTS_DIR)


@pytest.fixture(scope="module")
def future() -> pd.DataFrame:
    return pd.read_csv(FIXTURES_DIR / "fake_future.csv", dtype=str)


def test_contributions_sum_to_log_odds(predictor, future):
    """bias + sum(contributions) must equal the model's raw log-odds (before calibration)."""
    X = build_features(future, predictor.categories)
    contrib, bias = raw_contributions(predictor.model, X)
    p = np.clip(predictor.model.predict_proba(X), 1e-12, 1 - 1e-12)
    logit = np.log(p / (1 - p))
    np.testing.assert_allclose(contrib.sum(axis=1).to_numpy() + bias, logit, atol=1e-6)


def test_lgbm_contributions_exact_on_small_model():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500)})
    y = (df["a"] + rng.normal(size=500) > 0).astype(int).to_numpy()
    m = LGBMModel({"n_estimators": 20}).fit(df, y)
    raw = m.raw_contributions(df)
    logit = m.model_.predict_proba(df, raw_score=True)
    np.testing.assert_allclose(raw.sum(axis=1), logit, atol=1e-6)


def test_review_rows_lead_with_rule(predictor, future):
    res = predictor.predict_frame(future, with_reasons=True)
    ids = future["job_id"].tolist()
    expect = {"edge_unseen_tenant": "unseen_tenant", "edge_ftp": "unseen_category", "edge_7z": "unseen_category",
              "edge_huge_size": "out_of_range", "edge_bad_ts": "bad_timestamp", "edge_missing_latency": "missing_value"}
    for jid, rule in expect.items():
        i = ids.index(jid)
        assert res["decision"][i] == -1, jid
        assert res["reasons"][i][0]["direction"] == f"review: {rule}", jid


def test_predict_cli_on_fake_future(tmp_path):
    out = tmp_path / "pred.csv"
    subprocess.run([sys.executable, "-m", "src.predict", "--input", str(FIXTURES_DIR / "fake_future.csv"),
                    "--output", str(out)], check=True, cwd=ROOT)
    pred = pd.read_csv(out)
    assert list(pred.columns) == ["job_id", "p_fail", "decision"]
    assert set(pred["decision"].unique()) <= {1, 0, -1}
    assert pred["p_fail"].between(0, 1).all()
    assert len(pred) == len(pd.read_csv(FIXTURES_DIR / "fake_future.csv"))


def test_predict_handles_only_required_columns_and_garbage(predictor):
    junk = pd.DataFrame([{"job_id": "x"}, {"job_id": "y", "size_mb": "abc", "protocol": "carrier-pigeon"}])
    res = predictor.predict_frame(junk, with_reasons=True)
    assert res["decision"].tolist() == [-1, -1]
