"""Single home for every project constant: paths, seeds, costs, feature lists, split dates, thresholds.

Nothing else in the repo should hard-code any of these values.
"""
from __future__ import annotations

import os
from pathlib import Path

# --- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "train.csv"
_model_dir = Path(os.getenv("MODEL_DIR", "artifacts"))
ARTIFACTS_DIR = _model_dir if _model_dir.is_absolute() else ROOT / _model_dir
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
EDA_FIG_DIR = FIG_DIR / "eda"
DRIFT_FIG_DIR = FIG_DIR / "drift"
EDA_REPORT_PATH = REPORTS_DIR / "eda.md"
EDA_SUMMARY_PATH = REPORTS_DIR / "eda_summary.json"
RESULTS_PATH = REPORTS_DIR / "results.md"
RELIABILITY_PLOT_PATH = REPORTS_DIR / "reliability.png"
LEAKAGE_REPORT_PATH = REPORTS_DIR / "leakage_demo.md"
FIXTURES_DIR = ROOT / "tests" / "fixtures"

# Artifact file names (inside ARTIFACTS_DIR)
MODEL_FILE = "model.joblib"
CALIBRATOR_FILE = "calibrator.joblib"
CATEGORIES_FILE = "categories.json"
TRAIN_STATS_FILE = "train_stats.json"
METRICS_FILE = "metrics.json"
MODEL_INFO_FILE = "model_info.json"
LEAKAGE_METRICS_FILE = "leakage_demo.json"

# --- Runtime -------------------------------------------------------------------
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")
MAX_BATCH = 5000  # /predict/batch row limit

# --- Reproducibility ---------------------------------------------------------
SEED = 42
N_THREADS = 4  # fixed thread count so LightGBM/EBM results are reproducible run to run

# --- Costs (per job) and the derived decision threshold --------------------------
COST_FN = 20  # missed failure
COST_FP = 2  # false alarm
COST_ABSTAIN = 4  # sent to human review
# Alert when expected cost of alerting < expected cost of not alerting: (1-p)*FP < p*FN  <=>  p > FP/(FP+FN)
ALERT_THRESHOLD = COST_FP / (COST_FP + COST_FN)

# --- Columns -----------------------------------------------------------------
TARGET = "failed"
ID_COL = "job_id"
TENANT_COL = "tenant_id"
TS_COL = "job_start_ts"
TS_FORMAT = "%Y-%m-%d %H:%M:%S"
ID_COLUMNS = [ID_COL, TENANT_COL]  # never model features (tenant: future has unseen tenants)

# Known only after the job finishes -> leakage. Only src/leakage_demo.py (and the EDA leakage section) may read them.
LEAKY_COLUMNS = ["actual_duration_s", "retry_count", "partial_bytes_transferred", "error_code"]

CATEGORICAL = ["file_type", "protocol", "source", "region"]
NUMERIC = [
    "size_mb",
    "concurrent_jobs",
    "queue_depth",
    "dest_latency_ms",
    "chunk_size_mb",
    "hour_of_day",
    "day_of_week",
    "quota_warning",
]
SAFE_FEATURES = CATEGORICAL + NUMERIC  # raw job-start inputs the model may use

# Exactly the 15 columns a future batch contains (brief, requirement 9).
JOB_START_COLUMNS = [
    "job_id", "tenant_id", "file_type", "size_mb", "protocol", "source", "region", "job_start_ts",
    "hour_of_day", "day_of_week", "concurrent_jobs", "queue_depth", "dest_latency_ms",
    "chunk_size_mb", "quota_warning",
]

# Category values documented in docs/data_dictionary.md (EDA data-health check).
DOCUMENTED_CATEGORIES = {
    "file_type": ["csv", "parquet", "json", "xml", "xlsx", "pdf", "zip", "tar.gz"],
    "protocol": ["https", "sftp", "s3", "gcs", "azure-blob"],
    "source": ["api", "upload", "scheduled", "partner-push"],
    "region": ["eu-west-1", "us-east-1", "ap-southeast-1", "us-west-2", "eu-central-1"],
    "chunk_size_mb": [4, 8, 16, 32, 64],
}
UNSEEN = "__unseen__"  # category value used for anything not seen in training

# --- Engineered-feature thresholds (from reports/eda.md section 5 best single splits) ------
HIGH_CONCURRENCY_MIN = 16  # failure rate steps from 18.4% to 26.9% at concurrent_jobs >= 16
HIGH_QUEUE_MIN = 101  # failure rate steps from 18.3% to 24.8% at queue_depth > 100
ARCHIVE_TYPES = ["zip", "tar.gz"]  # only file types with CI above the overall rate

# --- Time split (train Jan-Apr, calibrate May, test June) --------------------
TRAIN_END = "2026-05-01"  # train: job_start_ts < TRAIN_END
CALIB_END = "2026-06-01"  # calibrate: TRAIN_END <= ts < CALIB_END ; test: ts >= CALIB_END
TEST_START = CALIB_END
TUNE_VAL_START = "2026-04-01"  # hyper-parameter search: fit Jan-Mar, validate April (June untouched)

# --- Validation / evaluation -------------------------------------------------------
N_TENANT_FOLDS = 5
RANDOM_TEST_SIZE = 0.2
ECE_BINS = 15
N_BOOTSTRAP = 1000  # bootstrap resamples for the cost-difference CI vs always-alert
CALIBRATION_MIN_SE = 2.0  # a calibrator must beat 'none' on May CV Brier by > 2 SE to be used

# --- Model search -------------------------------------------------------------------
N_SEARCH = 30
EARLY_STOPPING_ROUNDS = 100
MAX_TREES = 3000

# --- Decision / review rule ---------------------------------------------------------------
REVIEW_ON_UNSEEN_TENANT = os.getenv("REVIEW_ON_UNSEEN_TENANT", "true").lower() == "true"  # brief requires True
OOD_BOUNDS = "min_max"  # "min_max" (EDA recommendation) or "p0.1_p99.9"
N_REASONS = 3

# --- Drift ------------------------------------------------------------------------
PSI_MODERATE = 0.1
PSI_MAJOR = 0.25
PSI_BINS = 10
