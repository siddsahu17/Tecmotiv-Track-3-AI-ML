# AI usage

This project was built with one AI assistant, **Claude (Claude Code, model Claude Opus 5.5)**, run inside VS Code on the
author's laptop. No other person took part. This document says what the AI was asked to do, what it produced, how its
output was checked, and where it was wrong. The required AI log (every mistake, how it was noticed, what was done) is also
in [`decisions.md`](decisions.md#ai-log).

## How the AI was steered

The repo contains a `CLAUDE.md` file (kept out of git) with hard rules the assistant had to follow:

- never use the post-job columns as features; tenant_id and job_id are never features
- one feature pipeline (`src/features.py`) shared by training, the CLI and the API
- every constant in `src/config.py`; the alert threshold is computed from the costs, never typed in
- seed everything; choose models by expected cost on the time split, not AUC
- **never invent a number**: every number in reports and `decisions.md` must come from code that was run; anything not run
  or tested is marked NOT RUN / NOT TESTED
- run each step and show the real output before calling it done; log every AI mistake in the AI log

## What was asked (in order)

| # | Request | What the AI produced |
|---|---|---|
| 1 | Build a reproducible EDA, with every takeaway written only after reading the computed numbers | `src/eda.py`, `src/eda_report.py`, `reports/eda.md` (41 figures), `reports/eda_summary.json`, `notebooks/01_eda.ipynb` |
| 2 | A read-only status check of the repo against the brief (secrets, large files, requirement status, EDA problems) | A status table and a list of 5 EDA problems, all later fixed |
| 3 | Build the whole submission in 12 phases, verifying and committing after each | Leakage demo, validation framework, 4 models, calibration, decision/review rule, explanations, predict CLI, drift report, FastAPI service, Docker/Render config, `decisions.md`, README, clean-clone test |
| 4 | A Streamlit UI to test the API and browse the results | `ui/app.py` (`make ui`) |
| 5 | Help deploying to Render and checking the live service | Deploy steps; smoke test of the live URL; `X-Process-Time` header to separate server time from network time |
| 6 | Check what is still missing | Ran the doubled-false-alarm-cost what-if (`src/sensitivity.py`), removed a leftover stub file, this document |

## How the AI's output was checked

| Check | Evidence |
|---|---|
| Every phase was run, not just written | Real console output was shown before each phase commit (`git log` has one commit per phase) |
| Tests | 34 pytest tests (API 422s, 1,000-row batch < 2 s, every review rule, explanations sum to the model's log-odds, predict CLI on unseen values) |
| Reproducibility | `make run` twice: `reports/results.md` and `artifacts/metrics.json` byte-identical |
| Clean clone | Fresh `git clone` plus `train.csv`, then `make install && make run && make predict && make test && docker build`. All passed and the outputs were byte-identical to the committed ones |
| Numbers in `decisions.md` | A script extracted every decimal number in `decisions.md` and checked that it appears in a generated report or in `metrics.json` |
| Live deployment | Smoke test against https://tecmotiv-track-3-ai-ml.onrender.com: health, predict, unseen-tenant review, 422s, 1,000-row batch |
| Secrets | Regex scan of every tracked file; `.env` and `data/train.csv` are gitignored and not tracked |

## Where the AI was wrong, incomplete or unsafe (summary)

13 entries are logged in full in [`decisions.md`](decisions.md#ai-log). The most important:

1. **A wrong claim in the EDA:** it said June's failure rate was inside the Jan-May range when it was below it. Fixed by
   computing the sentence from the numbers.
2. **A biased metric:** the tenant-grouped AUC was pooled across folds, so a constant baseline scored 0.483 instead of 0.5.
   Now reported as the mean over folds.
3. **A harmful calibration choice:** the first selection rule would have shipped isotonic calibration, which on June cost
   *more* than always alerting (1.6583 vs 1.6034 per job). The rule now needs a > 2 SE gain. Because that margin was added
   after seeing June, this is disclosed in `results.md`.
4. **Hand-typed numbers** crept into generated reports twice; replaced with computed values.
5. **A reliability bug misdiagnosed:** a training run hung for about 2 hours and the AI called it a one-off. The clean-clone
   test hung again. The real cause, a Windows deadlock in EBM's process pool, was found and fixed by switching to threads,
   with bit-identical predictions.
6. **An incomplete drift report:** out-of-range and missing values were not counted as flags. Fixed.
7. **A shell edit that corrupted a source file** (SyntaxError), caught by the next run.

## What the AI did not do

- It did not push to GitHub or deploy. The author pushed, created the Render service and redeployed.
- It did not rewrite git history: `data/train.csv` remains in the first commit, and this is disclosed in the stand-ins table.
- It did not choose anything on the June test month except where disclosed (the calibration margin, item 3 above).

## Author's own entries

_(The author's own notes: what you asked beyond the list above, which AI suggestions you rejected or changed yourself, and
how you checked them. The brief asks for this in your own words.)_
