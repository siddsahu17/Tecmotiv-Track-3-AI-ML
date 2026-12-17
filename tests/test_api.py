"""API tests (FastAPI TestClient). Needs artifacts/ (created by `make run`, committed in the repo)."""
from __future__ import annotations

import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.config import FIXTURES_DIR, JOB_START_COLUMNS, MAX_BATCH, N_REASONS

VALID = {
    "job_id": "job_test_1", "tenant_id": "tenant_001", "file_type": "zip", "size_mb": 2048.5, "protocol": "sftp",
    "source": "api", "region": "eu-west-1", "job_start_ts": "2026-07-06 03:15:00", "hour_of_day": 3,
    "day_of_week": 0, "concurrent_jobs": 18, "queue_depth": 120, "dest_latency_ms": 80, "chunk_size_mb": 16,
    "quota_warning": 1,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_single_prediction_schema(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"job_id", "p_fail", "decision", "reasons", "model_version"}
    assert 0 <= body["p_fail"] <= 1
    assert body["decision"] in (1, 0, -1)
    assert len(body["reasons"]) == N_REASONS
    for reason in body["reasons"]:
        assert {"feature", "value", "contribution", "direction"} <= set(reason)
        assert reason["direction"] in ("raises risk", "lowers risk") or reason["direction"].startswith("review")


@pytest.mark.parametrize("change", [
    {"size_mb": -5},              # negative size
    {"hour_of_day": 25},          # out-of-range hour
    {"day_of_week": 7},
    {"size_mb": "abc"},           # wrong type
    {"quota_warning": 2},
    {"concurrent_jobs": -1},
    {"job_start_ts": "not-a-date"},
])
def test_invalid_values_give_422(client, change):
    assert client.post("/predict", json={**VALID, **change}).status_code == 422


@pytest.mark.parametrize("field", ["size_mb", "tenant_id", "job_start_ts"])
def test_missing_field_gives_422(client, field):
    body = {k: v for k, v in VALID.items() if k != field}
    assert client.post("/predict", json=body).status_code == 422


@pytest.mark.parametrize("change,rule", [
    ({"tenant_id": "tenant_999"}, "review: unseen_tenant"),
    ({"protocol": "ftp"}, "review: unseen_category"),
    ({"size_mb": 999999.0}, "review: out_of_range"),
    ({"hour_of_day": 4}, "review: time_mismatch"),
])
def test_unseen_or_odd_input_is_review_not_422(client, change, rule):
    r = client.post("/predict", json={**VALID, **change})
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == -1
    assert body["reasons"][0]["direction"] == rule


def test_batch_limit_and_empty(client):
    assert client.post("/predict/batch", json=[]).status_code == 422
    assert client.post("/predict/batch", json=[VALID] * (MAX_BATCH + 1)).status_code == 422


def test_batch_of_1000_under_2_seconds(client):
    df = pd.read_csv(FIXTURES_DIR / "fake_future.csv").head(1000)[JOB_START_COLUMNS]
    jobs = df.to_dict(orient="records")
    client.post("/predict/batch", json=jobs[:10])  # warm-up
    t0 = time.perf_counter()
    r = client.post("/predict/batch", json=jobs)
    elapsed = time.perf_counter() - t0
    print(f"\nbatch of {len(jobs)} rows: {elapsed:.3f} s")
    assert r.status_code == 200
    assert len(r.json()) == 1000
    assert [x["job_id"] for x in r.json()] == df["job_id"].tolist()
    assert elapsed < 2.0


def test_root_redirects_to_docs_and_process_time_header(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/docs"
    h = client.get("/health")
    assert float(h.headers["X-Process-Time"]) >= 0
