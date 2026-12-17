# Drift report: drift_shifted

Reference: `data/train.csv` (n = 40,000). Batch: `tests/fixtures/shifted_batch.csv` (n = 2,000). Batch timestamps: 2026-06-01 00:00:00 to 2026-06-30 23:26:00; 0.00% unparseable.

**Summary: 2 of 13 features flagged** (PSI >= 0.1, unseen values, values outside the training range, or more missing values). Model output PSI: 0.225 (moderate).

| Feature | Type | PSI | Verdict | KS stat | KS p | Chi-square p | Unseen values | Missing train -> batch | Outside train range |
|---|---|---|---|---|---|---|---|---|---|
| queue_depth | numeric | 1.7949 | major | 0.2860 | 2.06e-138 | - | 0 | 0.00% -> 0.00% | 27.75% |
| protocol | categorical | 0.3080 | major | - | - | 1.73e-159 | 0 | 0.00% -> 0.00% | - |
| tenant_id | categorical | 0.0284 | stable | - | - | 0.8015 | 0 | 0.00% -> 0.00% | - |
| day_of_week | numeric | 0.0074 | stable | 0.0332 | 0.0297 | - | 0 | 0.00% -> 0.00% | 0.00% |
| hour_of_day | numeric | 0.0057 | stable | 0.0237 | 0.2302 | - | 0 | 0.00% -> 0.00% | 0.00% |
| dest_latency_ms | numeric | 0.0051 | stable | 0.0179 | 0.5650 | - | 0 | 0.00% -> 0.00% | 0.00% |
| chunk_size_mb | numeric | 0.0032 | stable | 0.0167 | 0.6601 | - | 0 | 0.00% -> 0.00% | 0.00% |
| size_mb | numeric | 0.0031 | stable | 0.0193 | 0.4745 | - | 0 | 0.00% -> 0.00% | 0.00% |
| file_type | categorical | 0.0025 | stable | - | - | 0.7070 | 0 | 0.00% -> 0.00% | - |
| concurrent_jobs | numeric | 0.0025 | stable | 0.0098 | 0.9921 | - | 0 | 0.00% -> 0.00% | 0.00% |
| region | categorical | 0.0014 | stable | - | - | 0.6328 | 0 | 0.00% -> 0.00% | - |
| source | categorical | 0.0007 | stable | - | - | 0.7111 | 0 | 0.00% -> 0.00% | - |
| quota_warning | numeric | 0.0000 | stable | 0.0014 | 1.0000 | - | 0 | 0.00% -> 0.00% | 0.00% |

| Model output | PSI | Verdict | Mean P(fail) train -> batch | Review share train -> batch | Alert share (batch) |
|---|---|---|---|---|---|
| predicted P(fail) | 0.2250 | moderate | 0.2056 -> 0.2381 | 0.00% -> 27.75% | 72.25% |

## What moved, in plain words

- **queue_depth** shifted (major, PSI 1.795): mean 74.8 in training vs 116.4 in the batch; 27.8% of batch values are outside the training range.
- **protocol** mix changed (major, PSI 0.308).
- Model output: mean P(fail) 0.2056 (train) vs 0.2381 (batch), PSI 0.225 (moderate); 27.8% of batch rows go to review and 72.2% are alerts.

## Flagged features

![queue_depth](figures/drift/drift_shifted_queue_depth.png)

![protocol](figures/drift/drift_shifted_protocol.png)

