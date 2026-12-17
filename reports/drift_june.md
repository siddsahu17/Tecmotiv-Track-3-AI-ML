# Drift report: drift_june

Reference: `data/train.csv` rows before 2026-06-01 (n = 33,257). Batch: `data/train.csv` rows from 2026-06-01 (n = 6,743). Batch timestamps: 2026-06-01 00:00:00 to 2026-06-30 23:54:00; 0.00% unparseable.

**Summary: 1 of 13 features flagged** (PSI >= 0.1, unseen values, values outside the training range, or more missing values). Model output PSI: 0.001 (stable).

| Feature | Type | PSI | Verdict | KS stat | KS p | Chi-square p | Unseen values | Missing train -> batch | Outside train range |
|---|---|---|---|---|---|---|---|---|---|
| day_of_week | numeric | 0.0091 | stable | 0.0425 | 3.02e-09 | - | 0 | 0.00% -> 0.00% | 0.00% |
| tenant_id | categorical | 0.0062 | stable | - | - | 0.9950 | 0 | 0.00% -> 0.00% | - |
| queue_depth | numeric | 0.0032 | stable | 0.0139 | 0.2278 | - | 0 | 0.00% -> 0.00% | 0.00% |
| size_mb | numeric | 0.0026 | stable | 0.0138 | 0.2372 | - | 0 | 0.00% -> 0.00% | 0.00% |
| hour_of_day | numeric | 0.0019 | stable | 0.0128 | 0.3181 | - | 0 | 0.00% -> 0.00% | 0.00% |
| file_type | categorical | 0.0016 | stable | - | - | 0.2528 | 0 | 0.00% -> 0.00% | - |
| dest_latency_ms | numeric | 0.0014 | stable | 0.0121 | 0.3826 | - | 0 | 0.00% -> 0.00% | 0.01% |
| region | categorical | 0.0012 | stable | - | - | 0.1442 | 0 | 0.00% -> 0.00% | - |
| concurrent_jobs | numeric | 0.0009 | stable | 0.0053 | 0.9973 | - | 0 | 0.00% -> 0.00% | 0.00% |
| protocol | categorical | 0.0006 | stable | - | - | 0.4809 | 0 | 0.00% -> 0.00% | - |
| source | categorical | 0.0005 | stable | - | - | 0.3964 | 0 | 0.00% -> 0.00% | - |
| chunk_size_mb | numeric | 0.0004 | stable | 0.0057 | 0.9921 | - | 0 | 0.00% -> 0.00% | 0.00% |
| quota_warning | numeric | 0.0000 | stable | 0.0080 | 0.8606 | - | 0 | 0.00% -> 0.00% | 0.00% |

| Model output | PSI | Verdict | Mean P(fail) train -> batch | Review share train -> batch | Alert share (batch) |
|---|---|---|---|---|---|
| predicted P(fail) | 0.0014 | stable | 0.2057 -> 0.2051 | 0.00% -> 0.01% | 99.99% |

## What moved, in plain words

- No feature moved: every PSI is below 0.1 and no unseen category values appeared.
- **dest_latency_ms**: 0.01% of batch values are outside the training range (PSI still stable). These rows get decision -1 (review).
- Model output: mean P(fail) 0.2057 (train) vs 0.2051 (batch), PSI 0.001 (stable); 0.0% of batch rows go to review and 100.0% are alerts.

## Flagged features

![dest_latency_ms](figures/drift/drift_june_dest_latency_ms.png)

