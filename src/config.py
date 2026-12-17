"""Single home for every project constant (paths, seeds, costs, feature lists, split dates)."""
from __future__ import annotations

from pathlib import Path

# --- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "train.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
EDA_FIG_DIR = REPORTS_DIR / "figures" / "eda"
EDA_REPORT_PATH = REPORTS_DIR / "eda.md"
EDA_SUMMARY_PATH = REPORTS_DIR / "eda_summary.json"

# --- Reproducibility ---------------------------------------------------------
SEED = 42

# --- Costs (per job) -----------------------------------------------------------
COST_FN = 20  # missed failure
COST_FP = 2  # false alarm
COST_ABSTAIN = 4  # sent to human review


def alert_threshold() -> float:
    """Bayes-optimal alert threshold on calibrated p_fail: alert when p*FN > (1-p)*FP."""
    return COST_FP / (COST_FP + COST_FN)


# --- Columns -----------------------------------------------------------------
TARGET = "failed"
ID_COL = "job_id"
TENANT_COL = "tenant_id"  # never a raw feature: future data has unseen tenants
TS_COL = "job_start_ts"

# Known only after the job finishes -> leakage. Only src/leakage_demo.py and the EDA leakage section may touch them.
LEAKY_COLS = ["actual_duration_s", "retry_count", "partial_bytes_transferred", "error_code"]

CATEGORICAL_FEATURES = ["file_type", "protocol", "source", "region"]
NUMERIC_FEATURES = [
    "size_mb",
    "concurrent_jobs",
    "queue_depth",
    "dest_latency_ms",
    "chunk_size_mb",
    "hour_of_day",
    "day_of_week",
    "quota_warning",
]

# Category values documented in docs/data_dictionary.md (used for data-health checks and, later, API validation).
DOCUMENTED_CATEGORIES = {
    "file_type": ["csv", "parquet", "json", "xml", "xlsx", "pdf", "zip", "tar.gz"],
    "protocol": ["https", "sftp", "s3", "gcs", "azure-blob"],
    "source": ["api", "upload", "scheduled", "partner-push"],
    "region": ["eu-west-1", "us-east-1", "ap-southeast-1", "us-west-2", "eu-central-1"],
    "chunk_size_mb": [4, 8, 16, 32, 64],
}

# Exactly the columns future batches will contain.
FUTURE_COLUMNS = [
    "job_id", "tenant_id", "file_type", "size_mb", "protocol", "source", "region", "job_start_ts",
    "hour_of_day", "day_of_week", "concurrent_jobs", "queue_depth", "dest_latency_ms",
    "chunk_size_mb", "quota_warning",
]

# --- Time split (train Jan-Apr, calibrate May, test June) --------------------
CALIB_START = "2026-05-01"
TEST_START = "2026-06-01"
