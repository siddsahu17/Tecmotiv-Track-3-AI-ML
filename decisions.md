# Decisions

## Stand-ins (ambiguities resolved with the simplest defensible option)

| Topic | Ambiguity | Choice | Why |
|---|---|---|---|
| Python version | CLAUDE.md says 3.11; the repo's `.python-version` / `.venv` are 3.12 | Use 3.12 (the existing venv) | Everything is pinned and runs on it; switching would rebuild the environment for no gain. |
| `make` on Windows | GNU `make` is not on PATH on the dev machine | Run the Makefile with `mingw32-make`; the Makefile picks `.venv` python on Windows or Linux, else `python` | Same Makefile works locally and in Docker. |
| `docs/brief.md` | Referenced in CLAUDE.md but not in the repo | EDA relies on CLAUDE.md + `docs/data_dictionary.md` | Nothing else to go on; listed in the EDA open questions. |
| OOD review bounds | Brief suggests e.g. p0.1/p99.9 | Recommend training [min, max]; keep p0.1/p99.9 for drift monitoring | Review (cost 4) is never cheaper than alerting (<= 2), so it should only trigger on true extrapolation. Back-test numbers are in `reports/eda.md` §7. |

## AI log (where Claude got something wrong and how it was caught)

| Date | What was wrong | How it was caught | Fix |
|---|---|---|---|
| 2026-12-17 | EDA takeaway said "June is inside the Jan-May range". June (19.8%) is actually *below* every Jan-May month. | Proofreading the generated `reports/eda.md` against `eda_summary.json` | The sentence is now computed: it compares June with the Jan-May monthly min/max and says whether June's CI contains the overall rate. |
| 2026-12-17 | Column-overview table in `eda.md` showed every dtype as `object` (used `row.dtype`, the dtype of the row Series, instead of `row["dtype"]`). | Same proofread | Fixed in `src/eda_report.py`. |
| 2026-12-17 | Several report sentences had hand-typed numbers ("AUC 0.92-1.0", "1.2 GB", "hours 2-4", "16", "100", "9.1%"), which breaks the "no retyped numbers" rule. | Grep of `src/eda_report.py` for literal numbers | All derived from the summary (stump thresholds, CI-above-overall hours, computed alert threshold). |
