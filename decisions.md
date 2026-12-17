# Decisions

## Stand-ins (ambiguities resolved with the simplest defensible option)

| Topic | Ambiguity | Choice | Why |
|---|---|---|---|
| Python version | CLAUDE.md says 3.11; the repo's `.python-version` / `.venv` are 3.12 | Use 3.12 everywhere (venv and Docker `python:3.12-slim`) | The pinned versions (pandas 3.1, numpy 2.5, scipy 1.18) are tested on 3.12; using one interpreter version avoids "works locally, fails in Docker". |
| `make` on Windows | GNU `make` is not on PATH on the dev machine | Run the Makefile with `mingw32-make`; the Makefile picks the `.venv` python on Windows or Linux, else `python` | Same Makefile works locally and in Docker. |
| Brief location | CLAUDE.md points to `docs/brief.md`, which does not exist; the brief is the PDF `Track3_AI_ML.pdf` (kept out of git) | The PDF is the source of truth for requirements 1-9 | It is the document Tecmotiv issued. |
| OOD review bounds | The EDA instructions suggested p0.1/p99.9 bounds (the brief only says "out-of-range size") | Training [min, max] for numerics; p0.1/p99.9 kept for drift monitoring | Review (cost 4) is never cheaper than alerting (<= 2), so it should only fire on true extrapolation. Back-test in `reports/eda.md` §7: 1 June job flagged vs 14. |
| `data/train.csv` in git | It was committed in the initial commit (4.7 MB) | Untracked from phase 1 on and gitignored (`data/*.csv`); README says where to put it | The phase-12 check requires it not to be tracked. It still exists in the history of the first commit (`76ffb76`); removing it from history would need a force-push rewrite, which was not done. |

## AI log (where Claude got something wrong and how it was caught)

| Date | What was wrong | How it was caught | Fix |
|---|---|---|---|
| 2026-12-17 | EDA takeaway said "June is inside the Jan-May range". June (19.8%) is actually *below* every Jan-May month. | Proofreading the generated `reports/eda.md` against `eda_summary.json` | The sentence is now computed: it compares June with the Jan-May monthly min/max and says whether June's CI contains the overall rate. |
| 2026-12-17 | Column-overview table in `eda.md` showed every dtype as `object` (used `row.dtype`, the dtype of the row Series, instead of `row["dtype"]`). | Same proofread | Fixed in `src/eda_report.py`. |
| 2026-12-17 | Several report sentences had hand-typed numbers ("AUC 0.92-1.0", "1.2 GB", "hours 2-4", "16", "100", "9.1%"), which breaks the "no retyped numbers" rule. | Grep of `src/eda_report.py` for literal numbers | All derived from the summary (stump thresholds, CI-above-overall hours, computed alert threshold). |
| 2026-12-17 | Status check found: (a) the hour x day takeaway claimed hours 2-4 are high "across days", but hour 2 is high only Fri-Sun; (b) the EDA 2x2 table used `queue_depth >= 100` while the stump split is `> 100`; (c) the tenant conclusion said there was nothing to validate unseen tenants with, ignoring tenant-grouped folds, which the brief requires; (d) two stand-in rows were wrong (brief "missing", p0.1/p99.9 attributed to the brief). | Read-only status check against the heatmap, `eda_summary.json` and the brief PDF | (a) wording now "on most (not all) days"; (b) both use `HIGH_QUEUE_MIN` / `HIGH_CONCURRENCY_MIN` from config; (c) conclusion and finding 6 now point to GroupKFold on tenant; (d) rows rewritten above. |
| 2026-12-17 | A shell `sed`/heredoc edit turned `newline="\n"` into a literal line break, producing a SyntaxError in `src/eda.py`. | The next run failed with `SyntaxError: unterminated string literal` | Fixed with an exact file edit; multi-line patches are now written as Python files instead of shell one-liners. |
| 2026-12-17 | Phase 3: tenant-grouped AUC was computed on predictions pooled across 5 folds; the constant prior-rate baseline scored 0.483 instead of 0.5, because each fold's model is different and pooled ranking is biased. | The prior baseline must score exactly 0.5; it did not | AUC and PR-AUC for multi-fold schemes are now the mean over folds (pooled values kept as `auc_pooled`); costs/Brier stay pooled. |
| 2026-12-17 | Phase 4: the first `results.md` hard-coded "0.091", "9.1%", "~20%", "AUC 0.55" and "max PSI 0.009", and said the bootstrap CI "includes zero (or lies above it)" when it was exactly [0, 0] because the model alerts on 100% of jobs. | Reading the generated report against `metrics.json` | All numbers now come from config / `eda_summary.json` / the run; the text states that decisions are identical to always-alert and reports the lowest predicted P(fail). |
| 2026-12-17 | Phase 6 unit test for `time_mismatch` failed: the tiny test training set only had hour 10, so hour 11 was (correctly) also out of range. The test, not the rule, was wrong. | pytest failure | The test fixture now spans hours 0-23 and weekdays 0-6. |
| 2026-12-17 | Phase 5: the first calibration rule ("lowest 5-fold CV Brier inside May") picked isotonic for EBM on a May gain smaller than one standard error. On June, isotonic was worse than no calibration (Brier 0.15421 -> 0.15453) and, worse, cost **more than always-alert** (1.6583 vs 1.6034/job): it pushed 7% of jobs just under the 0.091 threshold although they still failed more often than that. | Reading the June calibration table (cost and alert-rate columns), not just Brier | Rule now requires a > 2 SE paired improvement over 'none' (config `CALIBRATION_MIN_SE`) and reports May CV cost too. Because the margin was added after seeing June, results.md states that June is no longer a fully untouched test of the calibrator choice. |

### Author's own entries

_(to be filled in by the author)_
