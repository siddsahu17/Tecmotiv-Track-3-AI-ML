"""Builds the test fixtures from data/train.csv (deterministic, seed from config).

fake_future.csv : 1,000 June jobs with leaky columns + target removed, dates shifted +35 days (5 whole weeks,
                  so day_of_week stays consistent) into July/August, plus hand-made edge cases:
                  unseen tenant, unseen protocol, unseen file type, absurd size, bad timestamp, missing value,
                  and an extra column that must be ignored.
shifted_batch.csv: 2,000 June jobs with synthetic drift (queue_depth + 40, 30% of jobs switched to sftp),
                  to prove drift_report.py detects drift.

Run: python tests/fixtures/build_fixtures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import DATA_PATH, FIXTURES_DIR, JOB_START_COLUMNS, SEED, TEST_START, TS_COL, TS_FORMAT  # noqa: E402

SHIFT = pd.Timedelta(days=35)


def june_rows(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    june = df[pd.to_datetime(df[TS_COL]) >= TEST_START]
    return june.sample(n=n, random_state=seed).sort_values(TS_COL).reset_index(drop=True)


def fake_future(df: pd.DataFrame) -> pd.DataFrame:
    f = june_rows(df, 1000, SEED)[JOB_START_COLUMNS].copy()
    f[TS_COL] = (pd.to_datetime(f[TS_COL]) + SHIFT).dt.strftime(TS_FORMAT)
    f["job_id"] = [f"future_{i:05d}" for i in range(len(f))]
    edge = f.head(6).copy()
    edge["job_id"] = ["edge_unseen_tenant", "edge_ftp", "edge_7z", "edge_huge_size", "edge_bad_ts", "edge_missing_latency"]
    edge.loc[0, "tenant_id"] = "tenant_999"
    edge.loc[1, "protocol"] = "ftp"
    edge.loc[2, "file_type"] = "7z"
    edge.loc[3, "size_mb"] = 999999
    edge.loc[4, TS_COL] = "not-a-timestamp"
    edge["dest_latency_ms"] = edge["dest_latency_ms"].astype(object)
    edge.loc[5, "dest_latency_ms"] = None
    out = pd.concat([f, edge], ignore_index=True)
    out["some_extra_column"] = "ignored"
    return out


def shifted_batch(df: pd.DataFrame) -> pd.DataFrame:
    s = june_rows(df, 2000, SEED + 1)[JOB_START_COLUMNS].copy()
    rng = np.random.default_rng(SEED)
    s["queue_depth"] = s["queue_depth"] + 40
    s.loc[rng.random(len(s)) < 0.30, "protocol"] = "sftp"
    return s


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    fake_future(df).to_csv(FIXTURES_DIR / "fake_future.csv", index=False, lineterminator="\n")
    shifted_batch(df).to_csv(FIXTURES_DIR / "shifted_batch.csv", index=False, lineterminator="\n")
    print("wrote tests/fixtures/fake_future.csv and tests/fixtures/shifted_batch.csv")


if __name__ == "__main__":
    main()
