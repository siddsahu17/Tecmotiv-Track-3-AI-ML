# IMDX job-failure early warning

Predicts, **at the moment a file-transfer job starts**, the probability that it will fail. It returns a decision
(1 = alert, 0 = ok, -1 = human review) and the top 3 reasons from real feature contributions. Leaky post-job columns are
excluded and their damage is demonstrated. Models are validated on a later month (time split) and on held-out tenants,
compared by expected cost (FN 20, FP 2, review 4) rather than AUC, and served as a FastAPI service.

**Honest headline:** the chosen model (EBM) reaches ROC AUC 0.6192 on the June test month, but every predicted
probability is above the cost-derived alert threshold (0.0909). So it alerts on every job and costs the same as
"always alert" (1.6034 per job). The details and reasons are in [`decisions.md`](decisions.md) and
[`reports/results.md`](reports/results.md).

**Live API:** https://tecmotiv-track-3-ai-ml.onrender.com (interactive docs: https://tecmotiv-track-3-ai-ml.onrender.com/docs). Free Render instance: the first request after ~15 idle minutes takes up to about a minute while it wakes up.

## Quickstart

```bash
git clone https://github.com/siddsahu17/Tecmotiv-Track-3-AI-ML.git
cd Tecmotiv-Track-3-AI-ML
# put the provided train.csv at data/train.csv (it is not committed)
make install          # creates .venv (uv if available, else python -m venv) and installs pinned requirements
make run              # leakage demo, validation, models, calibration, final artifacts, June drift report (about 6 min)
make predict INPUT=tests/fixtures/fake_future.csv OUTPUT=pred.csv
make test             # 33 tests: API 422s, batch of 1,000 < 2 s, OOD rules, explanations, predict CLI
make serve            # http://localhost:8000/docs
```

On Windows without GNU make, use `mingw32-make` with the same targets. Other targets: `make eda`,
`make drift BATCH=<csv>`, `make docker-build`, `make docker-run`. Python 3.12. Every dependency is pinned in
`requirements.txt`. `SEED = 42`: `make run` reproduced `reports/results.md` and `artifacts/metrics.json` byte-identically on
a second run.

The trained artifacts are committed in `artifacts/`, so `make predict`, `make serve`, `make test` and Docker work without
`train.csv`. `make run` regenerates them.

## Test UI (Streamlit)

```bash
make install-ui       # streamlit + altair, pinned in requirements-ui.txt (not in the API image)
make ui               # opens http://localhost:8501
```

Tabs: overview, predict one job (presets incl. unseen tenant / unseen protocol, time-consistency override, a 422 check),
batch predict (CSV upload or the fixture, P(fail) histogram, download), model comparison across splits, calibration and
the cost-threshold explorer, review-rule study, leakage demo, drift reports (and drift on an uploaded batch), and the EDA.
The sidebar sends predictions either to the API (`make serve`, Docker or the Render URL) or to the model in-process.
All numbers are read from `artifacts/` and `reports/`.

## Docker

```bash
make docker-build            # docker build -t imdx .
make docker-run              # docker run --rm -p 8000:8000 -e PORT=8000 imdx
curl http://localhost:8000/health
```

The image (`python:3.12-slim`, non-root `appuser`) bakes in `artifacts/`, so it builds without `data/train.csv`.
Measured locally: image 1.09 GB, memory 177 MiB after a 1,000-row batch, batch latency 0.19 s.

## Deploy (Render, free tier)

1. Push this repo to GitHub (`git push origin main`).
2. On https://dashboard.render.com: **New → Blueprint**, pick the repo. Render reads `render.yaml`
   (Docker runtime, free plan, health check `/health`) and click **Apply**.
   (Alternative: **New → Web Service → Docker**, same repo, no build/start command needed.)
3. Wait for the build (several minutes on the free tier); the URL looks like `https://imdx-failure-early-warning.onrender.com`.
4. Free instances sleep after about 15 idle minutes; the first request after that takes longer (cold start).

## API

| Endpoint | Body | Returns |
|---|---|---|
| `GET /health` | | `{status, model_version, model_type}` |
| `POST /predict` | one job (15 job-start fields) | `{job_id, p_fail, decision, reasons, model_version}` |
| `POST /predict/batch` | list of jobs (1 to 5,000) | list of the same objects, one vectorised pass |

Invalid input (wrong type, negative size, `hour_of_day` 25, missing field, unparseable timestamp) gets **422**.
Well-formed but unseen values (new tenant, protocol `ftp`, out-of-range size) are **not** errors: they get decision **-1**
with the rule that fired as the first reason.

```bash
curl -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "job_id": "demo_1", "tenant_id": "tenant_001", "file_type": "zip", "size_mb": 2048.5, "protocol": "sftp",
  "source": "api", "region": "eu-west-1", "job_start_ts": "2026-07-06 03:15:00", "hour_of_day": 3,
  "day_of_week": 0, "concurrent_jobs": 18, "queue_depth": 120, "dest_latency_ms": 80, "chunk_size_mb": 16,
  "quota_warning": 1}'
```

Real response (local run):

```json
{"job_id":"demo_1","p_fail":0.664562,"decision":1,"reasons":[
  {"feature":"quota_warning","value":1.0,"contribution":0.674584,"direction":"raises risk","detail":null},
  {"feature":"concurrent_jobs","value":18.0,"contribution":0.377898,"direction":"raises risk","detail":null},
  {"feature":"protocol","value":"sftp","contribution":0.264132,"direction":"raises risk","detail":null}],
 "model_version":"1.0.0"}
```

The same job with `"tenant_id": "tenant_999"` returns `"decision": -1`, and its first reason is
`{"feature": "tenant_id", "direction": "review: unseen_tenant", ...}`. Contributions are log-odds from the
uncalibrated model (`src/explain.py`).

### API latency (measured)

| Measurement | Where | Result |
|---|---|---|
| `POST /predict/batch`, 1,000 rows, FastAPI TestClient | `pytest -s tests/test_api.py -k 1000` (Windows laptop) | 0.407 s |
| `POST /predict/batch`, 1,000 rows, real HTTP via `curl` to `make serve` | local uvicorn, Windows laptop | 0.326 s |
| `POST /predict/batch`, 1,000 rows, real HTTP to the Docker container | local Docker | 0.193 s |
| `POST /predict/batch`, 1,000 rows, end to end from a laptop to the live Render service (3 runs) | Render free tier | 6.66 s, 3.66 s, 4.06 s (includes uploading ~300 KB of JSON and the download; server-side time: see below) |

## Results (June test month; train Jan-Apr)

| Model | AUC | PR-AUC | Brier | ECE | Cost/job | Alert rate |
|---|---|---|---|---|---|---|
| prior rate | 0.5000 | 0.1983 | 0.1590 | 0.0073 | 1.6034 | 1.000 |
| logistic regression | 0.6157 | 0.2836 | 0.1546 | 0.0067 | 1.6034 | 1.000 |
| LightGBM (tuned) | 0.6184 | 0.2859 | 0.1543 | 0.0150 | 1.6034 | 1.000 |
| **EBM (shipped)** | **0.6192** | **0.2861** | **0.1542** | **0.0077** | **1.6034** | **1.000** |
| always alert | | | | | 1.6034 | 1.000 |
| never alert | | | | | 3.9656 | 0.000 |

Tenant-grouped and random-split results, calibration, the review-rule study and the tenant-memorisation experiment are in
[`reports/results.md`](reports/results.md). The leakage demo (AUC 0.6097 honest vs 1.0000 with leaky columns) is in
[`reports/leakage_demo.md`](reports/leakage_demo.md).

![Reliability diagram](reports/reliability.png)

## Repo layout

```
src/config.py        every constant: paths, seed, costs, threshold, feature lists, split dates
src/features.py      the one feature pipeline (training, predict CLI and API all use it)
src/validation.py    time / tenant-grouped / random schemes through one evaluate()
src/metrics.py       evaluate(): AUC, PR-AUC, log loss, Brier, ECE, cost/job, alert & review rates
src/models.py        prior rate, logistic regression, LightGBM, EBM wrappers
src/calibration.py   isotonic / sigmoid calibrators, May-only selection rule, reliability plot
src/decide.py        cost threshold + readable out-of-distribution review rules
src/explain.py       top-3 reasons from real contributions
src/sensitivity.py   Q3 what-if: costs at a doubled false-alarm cost
src/train.py         `make run`: tuning, comparison, calibration, review study, final artifacts, results.md
src/predict.py       `make predict` + the Predictor shared with the API
src/api.py           FastAPI app
src/leakage_demo.py  requirement 1
src/eda.py           `make eda` (+ src/eda_report.py, notebooks/01_eda.ipynb)
ui/app.py            `make ui`: Streamlit test bench for the API and the project results
drift_report.py      requirement 6 (CLI)
artifacts/           model, calibrator, categories, train_stats.json, metrics.json (committed)
reports/             eda.md, leakage_demo.md, results.md, reliability.png, drift_*.md, figures/
tests/               pytest suite + fixtures (fake_future.csv, shifted_batch.csv, build_fixtures.py)
decisions.md         Q1-Q6, results, requirements table, stand-ins, AI log
AI_USAGE.md          how the AI assistant was used, checked, and where it was wrong
```

## Verification

Clean-clone test, run on 2026-12-18 against commit `3950086`: a fresh `git clone` (no `data/` folder: `train.csv` is not in
the repo), `train.csv` copied into `data/`, then:

| Step | Result |
|---|---|
| `make install` | OK (fresh `.venv`, pinned requirements) |
| `make run` | OK: leakage demo, tuning (best trial 25, 43 trees), EBM chosen, final model on 33,257 Jan-May jobs, June drift report |
| `make predict INPUT=tests/fixtures/fake_future.csv` | OK: 1,006 rows, alert 1000 / ok 0 / review 6 |
| `make test` | 33 passed |
| Reproducibility | `reports/results.md`, `reports/leakage_demo.md`, `artifacts/metrics.json`, `reports/drift_june.md` byte-identical to the committed versions |
| `docker build` | OK (1.09 GB image) |

Run on Windows with `mingw32-make`; the Linux path is exercised only through the Docker build (`make` itself inside Linux: **NOT TESTED**).
