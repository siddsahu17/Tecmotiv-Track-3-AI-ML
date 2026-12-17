# IMDX job-failure early warning

_Full README is completed in phase 12._

## API latency (measured)

| Measurement | Where | Result |
|---|---|---|
| `POST /predict/batch`, 1,000 rows, FastAPI TestClient | `pytest -s tests/test_api.py -k 1000` (Windows laptop) | 0.407 s |
| `POST /predict/batch`, 1,000 rows, real HTTP via `curl` to `make serve` | local uvicorn, Windows laptop | 0.326 s |
