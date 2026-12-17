# IMDX job-failure early warning

_Full README is completed in phase 12._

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
4. Free instances sleep after ~15 idle minutes; the first request after that takes longer (cold start).

## API latency (measured)

| Measurement | Where | Result |
|---|---|---|
| `POST /predict/batch`, 1,000 rows, FastAPI TestClient | `pytest -s tests/test_api.py -k 1000` (Windows laptop) | 0.407 s |
| `POST /predict/batch`, 1,000 rows, real HTTP via `curl` to `make serve` | local uvicorn, Windows laptop | 0.326 s |
