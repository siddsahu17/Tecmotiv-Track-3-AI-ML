"""Unit tests: one per out-of-distribution rule, plus the threshold rule itself."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import ALERT_THRESHOLD, COST_FN, COST_FP
from src.decide import compute_train_stats, decide, ood_flags

BASE = {
    "job_id": "j1", "tenant_id": "tenant_001", "file_type": "csv", "size_mb": 10.0, "protocol": "https",
    "source": "api", "region": "eu-west-1", "job_start_ts": "2026-03-02 10:15:00", "hour_of_day": 10,
    "day_of_week": 0, "concurrent_jobs": 3, "queue_depth": 50, "dest_latency_ms": 40, "chunk_size_mb": 8,
    "quota_warning": 0,
}


@pytest.fixture(scope="module")
def stats() -> dict:
    rows = []
    for i, (ft, pr, src, rg, ch) in enumerate([("csv", "https", "api", "eu-west-1", 8), ("zip", "sftp", "upload", "us-east-1", 64)]):
        rows.append({**BASE, "job_id": f"t{i}", "tenant_id": f"tenant_00{i + 1}", "file_type": ft, "protocol": pr,
                     "source": src, "region": rg, "chunk_size_mb": ch, "size_mb": [1.0, 100.0][i],
                     "dest_latency_ms": [10, 500][i], "concurrent_jobs": [0, 20][i], "queue_depth": [0, 150][i],
                     "hour_of_day": [0, 23][i], "day_of_week": [0, 6][i], "quota_warning": i})
    return compute_train_stats(pd.DataFrame(rows))


def rules(stats: dict, **changes) -> list[str]:
    return [f["rule"] for f in ood_flags(pd.DataFrame([{**BASE, **changes}]), stats)[0]]


def test_in_distribution_row_has_no_flags(stats):
    assert rules(stats) == []


def test_bad_timestamp(stats):
    assert "bad_timestamp" in rules(stats, job_start_ts="not-a-date")
    assert "bad_timestamp" in rules(stats, job_start_ts=None)


def test_time_mismatch(stats):
    assert rules(stats, hour_of_day=11) == ["time_mismatch"]
    assert rules(stats, day_of_week=3) == ["time_mismatch"]


def test_missing_value(stats):
    assert rules(stats, dest_latency_ms=None) == ["missing_value"]
    assert rules(stats, protocol="") == ["missing_value"]


def test_out_of_range(stats):
    assert rules(stats, size_mb=999999) == ["out_of_range"]
    assert rules(stats, dest_latency_ms=501) == ["out_of_range"]


def test_unseen_category(stats):
    assert rules(stats, protocol="ftp") == ["unseen_category"]
    assert rules(stats, file_type="7z") == ["unseen_category"]
    assert rules(stats, chunk_size_mb=128) == ["unseen_category"]


def test_unseen_tenant(stats):
    assert rules(stats, tenant_id="tenant_999") == ["unseen_tenant"]
    row = pd.DataFrame([{**BASE, "tenant_id": "tenant_999"}])
    assert ood_flags(row, stats, review_on_unseen_tenant=False)[0] == []


def test_later_dates_are_not_ood(stats):
    assert rules(stats, job_start_ts="2026-09-07 10:15:00", day_of_week=0) == []


def test_decision_threshold_comes_from_costs():
    assert ALERT_THRESHOLD == pytest.approx(COST_FP / (COST_FP + COST_FN))
    p = np.array([ALERT_THRESHOLD - 1e-9, ALERT_THRESHOLD + 1e-9, 0.9])
    assert decide(p, [[], [], [{"rule": "x"}]]).tolist() == [0, 1, -1]


def test_never_crashes_on_garbage(stats):
    junk = pd.DataFrame([{"size_mb": "abc", "hour_of_day": "x"}, {}])
    flags = ood_flags(junk, stats)
    assert len(flags) == 2 and all(len(f) > 0 for f in flags)
