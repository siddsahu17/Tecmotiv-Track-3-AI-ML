# Cost sensitivity: false-alarm cost doubled (decisions.md Q3)

June test month (n = 6,743), model `ebm` trained Jan-Apr, calibrator `none` (chosen on May). Lowest predicted P(fail) on June: 0.1047; 5% / 25% / 50% quantiles: 0.1214 / 0.1505 / 0.1875.

| FP cost | FN cost | Threshold FP/(FP+FN) | Model cost/job | Always alert | Never alert | Alert rate | Missed failures | False alarms |
|---|---|---|---|---|---|---|---|---|
| 2 | 20 | 0.0909 | 1.6034 | 1.6034 | 3.9656 | 1.000 | 0 | 5,406 |
| 4 | 20 | 0.1667 | 2.8966 | 3.2069 | 3.9656 | 0.652 | 304 | 3,363 |

With FP = 4 the threshold rises to 0.1667. The model then alerts on 65.2% of June jobs and costs 2.8966/job vs 3.2069 for always alert (a saving of 0.3102/job). At the real costs (FP = 2) it alerts on 100.0% and costs 1.6034/job vs 1.6034. This re-scores test-month predictions under a different cost matrix; no model or threshold was chosen on June.
