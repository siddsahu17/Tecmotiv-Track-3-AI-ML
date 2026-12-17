# Drift report: drift_fake_future

Reference: `data/train.csv` (n = 40,000). Batch: `tests/fixtures/fake_future.csv` (n = 1,006). Batch timestamps: 2026-07-06 00:30:00 to 2026-08-04 22:45:00; 0.10% unparseable.

**Summary: 5 of 13 features flagged** (PSI >= 0.1, unseen values, values outside the training range, or more missing values). Model output PSI: 0.007 (stable).

| Feature | Type | PSI | Verdict | KS stat | KS p | Chi-square p | Unseen values | Missing train -> batch | Outside train range |
|---|---|---|---|---|---|---|---|---|---|
| tenant_id | categorical | 0.0596 | stable | - | - | 0.0033 | 1 | 0.00% -> 0.00% | - |
| day_of_week | numeric | 0.0178 | stable | 0.0314 | 0.2813 | - | 0 | 0.00% -> 0.00% | 0.00% |
| concurrent_jobs | numeric | 0.0128 | stable | 0.0193 | 0.8526 | - | 0 | 0.00% -> 0.00% | 0.00% |
| chunk_size_mb | numeric | 0.0090 | stable | 0.0323 | 0.2521 | - | 0 | 0.00% -> 0.00% | 0.00% |
| size_mb | numeric | 0.0086 | stable | 0.0228 | 0.6768 | - | 0 | 0.00% -> 0.00% | 0.10% |
| dest_latency_ms | numeric | 0.0081 | stable | 0.0162 | 0.9566 | - | 0 | 0.00% -> 0.10% | 0.00% |
| file_type | categorical | 0.0071 | stable | - | - | 3.96e-07 | 1 | 0.00% -> 0.00% | - |
| source | categorical | 0.0069 | stable | - | - | 0.0915 | 0 | 0.00% -> 0.00% | - |
| queue_depth | numeric | 0.0067 | stable | 0.0167 | 0.9438 | - | 0 | 0.00% -> 0.00% | 0.00% |
| region | categorical | 0.0060 | stable | - | - | 0.2085 | 0 | 0.00% -> 0.00% | - |
| protocol | categorical | 0.0032 | stable | - | - | 9.79e-08 | 1 | 0.00% -> 0.00% | - |
| hour_of_day | numeric | 0.0031 | stable | 0.0206 | 0.7916 | - | 0 | 0.00% -> 0.00% | 0.00% |
| quota_warning | numeric | 0.0000 | stable | 0.0009 | 1.0000 | - | 0 | 0.00% -> 0.00% | 0.00% |

| Model output | PSI | Verdict | Mean P(fail) train -> batch | Review share train -> batch | Alert share (batch) |
|---|---|---|---|---|---|
| predicted P(fail) | 0.0069 | stable | 0.2056 -> 0.2071 | 0.00% -> 0.60% | 99.40% |

## What moved, in plain words

- **tenant_id** has 1 row(s) (0.1%) with values never seen in training: `tenant_999` x1. These rows get decision -1 (review).
- **file_type** has 1 row(s) (0.1%) with values never seen in training: `7z` x1. These rows get decision -1 (review).
- **protocol** has 1 row(s) (0.1%) with values never seen in training: `ftp` x1. These rows get decision -1 (review).
- **size_mb**: 0.10% of batch values are outside the training range (PSI still stable). These rows get decision -1 (review).
- **dest_latency_ms** missing rate rose from 0.00% to 0.10%; those rows get decision -1 (review).
- Model output: mean P(fail) 0.2056 (train) vs 0.2071 (batch), PSI 0.007 (stable); 0.6% of batch rows go to review and 99.4% are alerts.

## Flagged features

![tenant_id](figures/drift/drift_fake_future_tenant_id.png)

![size_mb](figures/drift/drift_fake_future_size_mb.png)

![dest_latency_ms](figures/drift/drift_fake_future_dest_latency_ms.png)

![file_type](figures/drift/drift_fake_future_file_type.png)

![protocol](figures/drift/drift_fake_future_protocol.png)

