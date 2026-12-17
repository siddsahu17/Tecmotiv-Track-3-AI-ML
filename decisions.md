# Decisions: IMDX failure early warning (Track 3, AI/ML)

Every number below was produced by code in this repo and can be read back from `artifacts/metrics.json`,
`reports/results.md`, `reports/leakage_demo.md`, `reports/eda.md` or the drift reports. Anything not run or not tested is
marked **NOT RUN** / **NOT TESTED**.

**Headline.** The shipped model is an Explainable Boosting Machine (EBM) with no extra calibration. On the June test month it
has ROC AUC 0.6192 and Brier 0.1542, but it alerts on 100% of June jobs: its lowest predicted P(fail) is 0.1047, above the
cost-derived threshold 0.0909. Its cost is therefore 1.6034 per job, **identical to "always alert"**. With the features
available at job start, no model we built beats always-alert on this cost matrix. The value delivered today is a calibrated
risk ranking with faithful reasons, plus a review rule for inputs the model has never seen.

---

## Q1. Which columns are excluded as leakage, and which was least obvious?

| Column | Why it is excluded (one sentence) |
|---|---|
| `error_code` | Written by the transfer engine when a job terminates with an error, so it does not exist at job start; it is the label restated with a reason. |
| `retry_count` | Retries happen during the transfer after something goes wrong, so it is 0 at start; in this data it is 0 for every success and >= 1 for every failure. |
| `actual_duration_s` | Only known once the job has ended, and failures run long (timeouts, retries), so it encodes the outcome. |
| `partial_bytes_transferred` | Bytes moved before failure (or the full size on success): known only at the end and, divided by `size_mb`, it states the outcome exactly. |
| `job_id` | A unique row identifier with no information about the job; any signal would be memorisation. |
| `tenant_id` (raw) | Future data contains unseen tenants, so a raw tenant column has no value for them and invites memorising per-tenant rates. |

**The damage** (same LightGBM, same random 80/20 split, `reports/leakage_demo.md`): job-start features only give AUC 0.6097
and 1.6102 per job. Adding the four leaky columns gives AUC 1.0000, Brier 0.0000 and cost 0.0000 per job. That is a perfect
model that would fail silently in production.

**Least obvious: `partial_bytes_transferred`.** On its own it looks like a size column (single-feature AUC only 0.597,
`reports/eda.md` §3). But its ratio to the declared size is exactly 1.0 for 100% of successes and never for failures, so the
rule "ratio < 1 means failed" is 100% accurate. Adding just this one column lifts the model from AUC 0.6097 to 0.9990: the
tree finds the ratio by itself.

## Q2. Why did the random split flatter, and by how much?

| Model (no tenant_id) | AUC random | AUC time (June) | AUC tenant-grouped |
|---|---|---|---|
| Logistic regression | 0.6259 | 0.6157 | 0.6201 |
| LightGBM (tuned) | 0.6298 | 0.6184 | 0.6226 |
| EBM | 0.6273 | 0.6192 | 0.6229 |

1. **Leaky columns:** +0.3903 AUC on the random split (0.6097 to 1.0000, table in Q1). A random split cannot tell you a column
   doesn't exist at prediction time. Only reading the data dictionary and thinking about time can.
2. **Tenant memorisation:** LightGBM *with* `tenant_id` scores AUC 0.6332 on the random split (tenants shared) but 0.6226 on
   unseen tenants. That's a 0.0107 gap that is pure memorisation.
3. **Temporal mixing:** without leakage or tenant_id, random still reads 0.0081-0.0114 AUC higher than June. It trains on
   jobs from after the test jobs.

Cost per job differs between splits mainly because of the base rate, not skill. Always-alert costs 1.5910 on the random split
and 1.6034 on June, because June's failure rate is lower. Every model's cost equals always-alert on every split.

## Q3. Alert threshold: derivation, and what if the false-alarm cost doubles?

See **Decision rule derivation** below. Summary: alert when 2(1-p) < 20p, i.e. p > 2/22 = 1/11 ≈ 0.0909, computed in
`src/config.py` as `COST_FP / (COST_FP + COST_FN)`. If FP doubles to 4, p* = 4/24 = 1/6 ≈ 0.167.

Re-scoring the validated model's June predictions (`python -m src.sensitivity`, `reports/cost_sensitivity.md`):

| FP cost | Threshold | Model cost/job | Always alert | Alert rate | Missed failures | False alarms |
|---|---|---|---|---|---|---|
| 2 (real) | 0.0909 | 1.6034 | 1.6034 | 1.000 | 0 | 5,406 |
| 4 (doubled) | 0.1667 | 2.8966 | 3.2069 | 0.652 | 304 | 3,363 |

With the real costs the model alerts on everything. If false alarms cost 4, it stops alerting on the lowest-risk 34.8% of jobs and saves 0.3102 per job against always-alert. The model's ranking has value; the 20:2 cost matrix is what makes "alert on everything" optimal. (This is a what-if on test-month predictions; nothing was chosen on June.)

## Q4. How does the abstain rule decide, how often does it fire, and why is that the right trade-off?

`src/decide.py` returns -1 (review) if any out-of-distribution rule fires. The rules are: unparseable timestamp,
hour/day-of-week inconsistent with the timestamp, a missing value, a numeric outside the training [min, max], an unseen
category (including an unseen `chunk_size_mb`), and an unseen tenant. The rule that fired is the first reason returned.
Review never wins on cost for a trusted probability (it costs 4, while alerting costs at most 2), so it only exists for inputs
where p can't be trusted.

| Evaluation | Review share | Cost/job with rule | Cost/job without |
|---|---|---|---|
| June test (rules fitted on Jan-Apr) | 0.01% (1 of 6,743: one out-of-range value) | 1.6037 | 1.6034 |
| Tenant folds, unseen-tenant rule ON (default) | 100.00% | 4.0000 | 1.5911 |
| Tenant folds, unseen-tenant rule OFF | 0.00% | 1.5911 | 1.5911 |

**The trade-off, honestly.** For June-like data the rule is almost free: +0.0003 per job, 1 review. For brand-new tenants it
is expensive. Every job from an unseen tenant costs 4 instead of about 1.59. The tenant-grouped folds show the model is
*not* worse on new tenants (AUC 0.6229 vs 0.6273 when tenants are known), so on cost alone the unseen-tenant rule is not
justified. We keep it ON because the brief explicitly asks that unseen tenants be reviewed, and because a new customer's first
jobs carry risks the features can't see (onboarding misconfiguration, auth, quotas). It is a config switch
(`REVIEW_ON_UNSEEN_TENANT=false`). Our recommendation, **not implemented**: review only a new tenant's first N jobs, then
treat them like everyone else.

## Q5. Which future change would hurt most, and what would you monitor?

1. **Many new tenants.** This is the largest measured cost effect: with the brief's rule, every job from an unseen tenant
   costs 4 instead of about 1.6 (Q4). Monitor the unseen-tenant share and the review share in `drift_report.py` (it lists
   unseen values with counts).
2. **Load moving beyond the training range.** In the synthetic shift (`reports/drift_shifted.md`, queue_depth + 40, 30% sftp),
   PSI is 1.795 for queue_depth and 0.308 for protocol. 27.8% of jobs exceed the training range and go to review, and the
   prediction PSI is 0.225.
3. **A change in what causes failures (concept drift).** No input-only monitor can see it. Once outcomes arrive, track the
   weekly realised failure rate against the mean predicted P(fail), Brier/ECE, and cost per job against always-alert.
   A base rate falling below about 9% would make "ok" decisions worth making, and only fresh labels would show it.

What we monitor: `drift_report.py --batch <new week>` (PSI per feature, KS/chi-square, unseen values, missing rates,
out-of-range share, prediction PSI), plus the review share from the API. Within Jan-Jun there was no drift (June vs Jan-May:
every feature PSI < 0.01, prediction PSI 0.001, `reports/drift_june.md`).

## Q6. What can this dataset simply not tell us?

- **Whether an alert helps.** We have no record of operator actions, so we can't know whether alerting prevents failures. The
  cost matrix assumes it does.
- **How genuinely new tenants behave.** All 60 tenants appear from January on; tenant-grouped folds only simulate newness.
- **Seasonality or long-term trends.** We have six months, with no holidays, quarter-ends or yearly cycles.
- **Why tenants differ.** Tenant failure rates range 15.1%-28.1% and are not explained by the job-start features
  (`reports/eda.md` §8). The cause (customer infrastructure, plan, network) isn't in the data.
- **True sizes of clipped jobs** (`size_mb` piles up at 0.1 and 50,000), and whether `dest_latency_ms = 0` is a failed health check.
- **Which failure types are preventable.** `error_code` exists only after the fact, so we can't train a model per failure type
  at job start.

---

## Results

Time split (train Jan-Apr, test June, n = 6,743). Full table for all splits: `reports/results.md`.

| Model | AUC | PR-AUC | Brier | ECE | LogLoss | Cost/job | Alert rate |
|---|---|---|---|---|---|---|---|
| prior rate | 0.5000 | 0.1983 | 0.1590 | 0.0073 | 0.4982 | 1.6034 | 1.000 |
| logistic regression | 0.6157 | 0.2836 | 0.1546 | 0.0067 | 0.4847 | 1.6034 | 1.000 |
| LightGBM (tuned) | 0.6184 | 0.2859 | 0.1543 | 0.0150 | 0.4840 | 1.6034 | 1.000 |
| **EBM (chosen)** | **0.6192** | **0.2861** | **0.1542** | **0.0077** | **0.4836** | **1.6034** | **1.000** |
| *always alert* | | | | | | 1.6034 | 1.000 |
| *never alert* | | | | | | 3.9656 | 0.000 |

- **Model choice:** lowest June cost, with AUC breaking the tie. All three tie on cost, so EBM wins on AUC; the AUC gaps
  (<= 0.0035) are within noise. The 95% bootstrap CI of the cost difference vs always-alert is [0.0000, 0.0000]: the
  decisions are identical.
- **Calibration:** neither method helped. EBM June Brier is 0.15421 uncalibrated and 0.15453 with isotonic; ECE goes from
  0.0077 to 0.0120. Isotonic would even have raised cost to 1.6583. The May-only selection rule (> 2 SE gain required) keeps
  "none". The only June result below always-alert was logistic regression + isotonic (1.5966), which May cross-validation did
  not select (May CV cost 1.6027 vs 1.5871 uncalibrated). Picking it now would be choosing on the test set.

![Reliability diagram](reports/reliability.png)

## What I left out and why

- **Tenant failure-rate feature** (smoothed, training-window only): the effect is real but only moderately stable
  (Spearman 0.51 between Jan-May and June per tenant). It adds nothing for new tenants and couldn't be validated without
  tuning on test folds. Left out to keep the pipeline tenant-free.
- **Tuning LR and EBM:** only LightGBM got a search (30 configs). LR uses C = 1 and EBM uses defaults. All three reach the same
  cost, so more tuning couldn't change the decision.
- **Re-scoring at other cost matrices** (Q3 FP = 4) and threshold optimisation on validation data: the brief asks for a
  threshold derived from costs, which is what ships.
- **Review limited to a new tenant's first N jobs:** recommended in Q4, not implemented.
- **Production monitoring service and alerts, API auth, rate limiting, CI pipeline:** out of scope for 24 hours. Drift is a
  CLI report.
- **XGBoost / neural nets:** with single-feature AUCs <= 0.55 and the three model families within 0.0035 AUC, a fourth family
  was not the best use of time.

---

## Requirements table

| # | Requirement | Where (file / command) | Status | Tested? |
|---|---|---|---|---|
| 1 | Data audit and leakage demo | `src/leakage_demo.py`, `reports/leakage_demo.md`, Q1 | Done | Yes (`make run`) |
| 2 | Validation: time, tenant-grouped, random contrast | `src/validation.py`, `reports/results.md`, Q2 | Done | Yes |
| 3 | Three or more models, cost and AUC | `src/models.py`, `src/train.py`, `reports/results.md` | Done | Yes |
| 4 | Calibration: Brier, ECE, reliability plot, method | `src/calibration.py`, `reports/reliability.png` | Done | Yes |
| 5 | Cost-derived threshold and abstain rule | `src/config.py`, `src/decide.py`, Q3/Q4 | Done | Yes (`tests/test_decide.py`) |
| 6 | Drift report | `drift_report.py`, `reports/drift_june.md`, `drift_fake_future.md`, `drift_shifted.md` | Done | Yes |
| 7 | Faithful top-3 reasons | `src/explain.py` | Done | Yes (contributions sum to log-odds, `tests/test_explain_predict.py`) |
| 8 | API: /predict, /predict/batch, 422, < 2 s per 1,000 rows | `src/api.py`, `tests/test_api.py` | Done locally | Yes locally (0.41 s TestClient, 0.33 s HTTP, 0.19 s in Docker). Live URL: **NOT TESTED until deployed** |
| 9 | `make predict` on future data | `src/predict.py`, `tests/fixtures/fake_future.csv` | Done | Yes |
| T | `make run` reproducible with fixed seeds | `Makefile`, `SEED = 42` | Done | Yes (`results.md` and `metrics.json` byte-identical across two runs) |
| T | Docker, `.env.example`, Makefile | `Dockerfile`, `.env.example`, `Makefile`, `render.yaml` | Done | Yes (built and run locally) |
| T | Public deployment | https://tecmotiv-track-3-ai-ml.onrender.com (Render, `render.yaml`) | Done | Yes: /health 200, /predict 200 (same p_fail as local), unseen tenant -> -1, invalid input -> 422, 1,000-row batch 200 (end-to-end 3.7-6.7 s from a laptop, see README) |
| T | Clean clone runs | README "Verification" | Done | Yes: fresh clone + `train.csv` -> install, run, predict, test (33 passed), outputs byte-identical, `docker build` OK |
| D | decisions.md Q1-Q6, results, reliability plot, stand-ins, AI log | this file | Done | n/a |

## Stand-ins and assumptions

| Topic | Ambiguity | Choice | Why |
|---|---|---|---|
| Python version | CLAUDE.md says 3.11; the repo's `.python-version` / `.venv` are 3.12 | Use 3.12 everywhere (venv and Docker `python:3.12-slim`) | The pinned versions (pandas 3.1, numpy 2.5, scipy 1.18) are tested on 3.12; using one interpreter version avoids "works locally, fails in Docker". |
| `make` on Windows | GNU `make` is not on PATH on the dev machine | Run the Makefile with `mingw32-make`; the Makefile picks the `.venv` python on Windows or Linux, else `python` | Same Makefile works locally and in Docker. |
| Brief location | CLAUDE.md points to `docs/brief.md`, which does not exist; the brief is the PDF `Track3_AI_ML.pdf` (kept out of git) | The PDF is the source of truth for requirements 1-9 | It is the document Tecmotiv issued. |
| OOD review bounds | The EDA instructions suggested p0.1/p99.9 bounds (the brief only says "out-of-range size") | Training [min, max] for numerics; p0.1/p99.9 kept for drift monitoring | Review (cost 4) is never cheaper than alerting (<= 2), so it should only fire on true extrapolation. Back-test in `reports/eda.md` §7: 1 June job flagged vs 14. |
| `data/train.csv` in git | It was committed in the initial commit (4.7 MB) | Untracked from phase 1 on and gitignored (`data/*.csv`); README says where to put it | The file is not tracked any more. It still exists in the history of the first commit (`76ffb76`); removing it from history would need a force-push rewrite, which was not done. |
| Shipped model vs validated model | The brief asks for honest test numbers and a deployed model | Test numbers come from train Jan-Apr / calibrate May / test June. The shipped model is the same configuration refitted on Jan-May; its calibrator would be fitted on June, but the selection rule chose "none" | Uses one more month of data for the model that serves predictions, without reusing June for anything reported as a test result. |
| Artifacts in git | The container must build without `train.csv` | `artifacts/` (model about 9 MB, JSON files) is committed | Small enough; the Docker image and the deployed API need no training data. `make run` regenerates them. |
| API bad timestamp | The CLI must not crash on bad timestamps; the API must 422 on invalid input | API: unparseable `job_start_ts` -> 422 (it is a typed `datetime` field). CLI: same value -> decision -1 with reason `bad_timestamp` | A batch file can't be rejected row by row, but an API caller can fix and resend. |
| Calibrator selection | The brief says "apply a calibration method"; noise-level Brier gains can pick a harmful method | Choose inside May by 5-fold CV Brier, only if > 2 SE better than none (`CALIBRATION_MIN_SE`) | Keeps June untouched; see the AI log for why the margin exists. |
| Tie-break between models | All models have identical June cost | AUC breaks the tie (EBM) | The pre-stated rule; the AUC gaps are noise, so LightGBM or LR would be equally defensible. |
| Unseen-tenant review | Brief: unseen tenant -> review; data: model is as good on new tenants | Rule ON by default, switchable by env var | Follows the brief; trade-off quantified in Q4. |
| Test UI dependencies | CLAUDE.md: pin every dependency in requirements.txt; the UI is optional | Streamlit and Altair pinned in `requirements-ui.txt`, which includes `requirements.txt` | Keeps the API Docker image and `make install` unchanged; the UI is a local test bench, not part of the deployed service. |
| Tenant folds and pooled AUC | Each fold has its own model | AUC / PR-AUC reported as the mean over folds; cost/Brier pooled | Pooled ranking across different models is biased (see AI log). |

## Decision rule derivation (requirement 5)

Let p = calibrated P(fail) for one job. Expected cost of each action:

| Action | Cost if the job fails (prob. p) | Cost if it succeeds (prob. 1-p) | Expected cost |
|---|---|---|---|
| alert (1) | 0 | FP = 2 | 2(1 - p) |
| ok (0) | FN = 20 | 0 | 20p |
| review (-1) | 4 | 4 | 4 |

- **Alert vs ok:** alert when 2(1 - p) < 20p, i.e. p > 2 / (2 + 20) = **1/11 ≈ 0.0909** (`ALERT_THRESHOLD = COST_FP / (COST_FP + COST_FN)` in `src/config.py`, never hard-coded).
- **If the false-alarm cost doubles (FP = 4):** p* = 4 / (4 + 20) = **1/6 ≈ 0.167**. Fewer alerts; jobs with 0.091 < p <= 0.167 become "ok".
- **Review never wins on cost:** the best of alert/ok costs min(2(1 - p), 20p) <= 2(1 - p) <= 2 < 4 for every p. So abstaining is only rational when p itself cannot be trusted: the input is out of distribution (unseen tenant or category, out-of-range value, bad/inconsistent timestamp, missing value). Those rules live in `src/decide.py`, outside the model.

---

## AI log

**Tool used:** Claude (Claude Code) as the only assistant. A fuller write-up of how the AI was used and checked is in [`AI_USAGE.md`](AI_USAGE.md).

**Main things asked:**
1. Build a reproducible EDA (`src/eda.py`, report, notebook, summary JSON) with takeaways written only from computed numbers.
2. A read-only status check of the repo against the brief: secrets, large files, requirement status, EDA problems.
3. Build the whole submission in 12 phases (leakage demo, validation, models, calibration, decision rule, explanations,
   predict CLI, drift report, API, Docker, docs), committing and verifying after each phase.

**Every time the AI was wrong, incomplete or unsafe:**

| Date | What was wrong | How it was caught | Fix |
|---|---|---|---|
| 2026-12-17 | EDA takeaway said "June is inside the Jan-May range". June (19.8%) is actually *below* every Jan-May month. | Proofreading the generated `reports/eda.md` against `eda_summary.json` | The sentence is now computed: it compares June with the Jan-May monthly min/max and says whether June's CI contains the overall rate. |
| 2026-12-17 | Column-overview table in `eda.md` showed every dtype as `object` (used `row.dtype`, the dtype of the row Series, instead of `row["dtype"]`). | Same proofread | Fixed in `src/eda_report.py`. |
| 2026-12-17 | Several report sentences had hand-typed numbers ("AUC 0.92-1.0", "1.2 GB", "hours 2-4", "16", "100", "9.1%"), which breaks the "no retyped numbers" rule. | Grep of `src/eda_report.py` for literal numbers | All derived from the summary (stump thresholds, CI-above-overall hours, computed alert threshold). |
| 2026-12-17 | Status check found: (a) the hour x day takeaway claimed hours 2-4 are high "across days", but hour 2 is high only Fri-Sun; (b) the EDA 2x2 table used `queue_depth >= 100` while the stump split is `> 100`; (c) the tenant conclusion said there was nothing to validate unseen tenants with, ignoring tenant-grouped folds, which the brief requires; (d) two stand-in rows were wrong (brief "missing", p0.1/p99.9 attributed to the brief). | Read-only status check against the heatmap, `eda_summary.json` and the brief PDF | (a) wording now "on most (not all) days"; (b) both use `HIGH_QUEUE_MIN` / `HIGH_CONCURRENCY_MIN` from config; (c) conclusion and finding 6 now point to GroupKFold on tenant; (d) rows rewritten. |
| 2026-12-17 | A shell `sed`/heredoc edit turned `newline="\n"` into a literal line break, producing a SyntaxError in `src/eda.py`. | The next run failed with `SyntaxError: unterminated string literal` | Fixed with an exact file edit; multi-line patches are now written as Python files instead of shell one-liners. |
| 2026-12-17 | Phase 3: tenant-grouped AUC was computed on predictions pooled across 5 folds; the constant prior-rate baseline scored 0.483 instead of 0.5, because each fold's model is different and pooled ranking is biased. | The prior baseline must score exactly 0.5; it did not | AUC and PR-AUC for multi-fold schemes are now the mean over folds (pooled values kept as `auc_pooled`); costs/Brier stay pooled. |
| 2026-12-17 | Phase 4: the first `results.md` hard-coded "0.091", "9.1%", "~20%", "AUC 0.55" and "max PSI 0.009", and said the bootstrap CI "includes zero (or lies above it)" when it was exactly [0, 0] because the model alerts on 100% of jobs. | Reading the generated report against `metrics.json` | All numbers now come from config / `eda_summary.json` / the run; the text states that decisions are identical to always-alert and reports the lowest predicted P(fail). |
| 2026-12-17 | Phase 6 unit test for `time_mismatch` failed: the tiny test training set only had hour 10, so hour 11 was (correctly) also out of range. The test, not the rule, was wrong. | pytest failure | The test fixture now spans hours 0-23 and weekdays 0-6. |
| 2026-12-17 | Phase 5: the first calibration rule ("lowest 5-fold CV Brier inside May") picked isotonic for EBM on a May gain smaller than one standard error. On June, isotonic was worse than no calibration (Brier 0.15421 -> 0.15453) and, worse, cost **more than always-alert** (1.6583 vs 1.6034/job): it pushed 7% of jobs just under the 0.091 threshold although they still failed more often than that. | Reading the June calibration table (cost and alert-rate columns), not just Brier | Rule now requires a > 2 SE paired improvement over 'none' (config `CALIBRATION_MIN_SE`) and reports May CV cost too. Because the margin was added after seeing June, results.md states that June is no longer a fully untouched test of the calibrator choice. |
| 2026-12-17 | Phase 5 (incomplete): a training run was left in the background with its output piped through `grep` (buffered), so when the EBM worker processes hung, nothing showed it for about 2 hours. | The author asked for progress; output files had not changed since the run started | Killed the hung processes, reran with unbuffered logging plus a live monitor that also matches errors. That rerun passed, so I wrongly treated the hang as a one-off. |
| 2026-12-18 | Phase 12: the clean-clone `make run` hung the same way (13+ min, no output). Diagnosis: the main process spun on one core while the four EBM worker processes were idle, the signature of a joblib/loky process-pool deadlock on Windows. My earlier "one-off" conclusion was wrong. | Clean-clone test plus CPU sampling of each process | `EBMModel.fit` now runs EBM's parallel bagging on threads (`joblib.parallel_config(backend="threading")`). Tested: bit-identical predictions (max difference 0.0) and faster (47 s vs 79 s per fit). |
| 2026-12-17 | Phase 6: `results.md` claimed the model's quality on unseen tenants "is the same as on known tenants" without citing the known-tenant number. | Reading the review section | The sentence now cites both AUCs (tenant folds vs random split). |
| 2026-12-17 | Phase 9: the first drift report counted only PSI and unseen categories as flags, so the fake-future batch's out-of-range size (999999) and new missing latency were in the table but not in the summary or the plain-words section. | Reading `reports/drift_fake_future.md` against the known edge cases in the fixture | Flags now also cover values outside the training range and any increase in missing values; each is explained in plain words. |

### Author's own entries

_(to be filled in by the author: your own prompts, and any AI output you rejected or corrected yourself)_
