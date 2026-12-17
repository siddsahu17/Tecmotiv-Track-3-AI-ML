"""Requirement 8: FastAPI service. Run with `make serve` (uvicorn src.api:app).

* GET  /health          -> status + model_version
* POST /predict         -> one job  -> {job_id, p_fail, decision, reasons, model_version}
* POST /predict/batch   -> list of jobs (max MAX_BATCH) -> list of the same objects, one vectorised pass

Validation: malformed input (wrong types, negative size, hour 25, missing fields, bad timestamp) is a 422 from
Pydantic. Values that are well-formed but unseen in training (new tenant, protocol "ftp", ...) are NOT errors:
they return decision -1 (review) with the rule that fired as the first reason.
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Annotated, Any, Literal

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from src.config import MAX_BATCH, TS_FORMAT
from src.predict import Predictor

logging.basicConfig(level=os.getenv("LOG_LEVEL", "info").upper())
log = logging.getLogger("imdx.api")

Name = Annotated[str, Field(min_length=1, max_length=128)]


class Job(BaseModel):
    """The 15 fields known at job start (docs/data_dictionary.md). Extra fields are ignored."""

    model_config = ConfigDict(extra="ignore")

    job_id: Name
    tenant_id: Name
    file_type: Name
    size_mb: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    protocol: Name
    source: Name
    region: Name
    job_start_ts: datetime
    hour_of_day: Annotated[int, Field(ge=0, le=23)]
    day_of_week: Annotated[int, Field(ge=0, le=6)]
    concurrent_jobs: Annotated[int, Field(ge=0)]
    queue_depth: Annotated[int, Field(ge=0)]
    dest_latency_ms: Annotated[int, Field(ge=0)]
    chunk_size_mb: Annotated[int, Field(gt=0)]
    quota_warning: Literal[0, 1]


class Reason(BaseModel):
    feature: str
    value: str | float | int | None
    contribution: float | None = Field(description="log-odds contribution (None for a review rule)")
    direction: str
    detail: str | None = None


class Prediction(BaseModel):
    job_id: str
    p_fail: float
    decision: Literal[1, 0, -1]
    reasons: list[Reason]
    model_version: str


class Health(BaseModel):
    status: str
    model_version: str
    model_type: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = Predictor()  # load artifacts once
    log.info("loaded model %s (%s)", app.state.predictor.model_version, app.state.predictor.info.get("model_type"))
    yield


app = FastAPI(title="IMDX job-failure early warning", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def process_time_header(request: Request, call_next):
    """X-Process-Time = server-side seconds, so latency can be measured without the client's network time."""
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time"] = f"{time.perf_counter() - t0:.4f}"
    return response


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


def _ts(dt: datetime) -> str:
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt.strftime(TS_FORMAT)


def _predict(predictor: Predictor, jobs: list[Job]) -> list[dict[str, Any]]:
    df = pd.DataFrame([j.model_dump() for j in jobs])
    df["job_start_ts"] = [_ts(j.job_start_ts) for j in jobs]
    res = predictor.predict_frame(df, with_reasons=True)
    return [{"job_id": jid, "p_fail": float(p), "decision": int(d), "reasons": r, "model_version": predictor.model_version}
            for jid, p, d, r in zip(df["job_id"], res["p_fail"], res["decision"], res["reasons"])]


@app.get("/health", response_model=Health)
def health(request: Request) -> dict[str, str]:
    pr: Predictor = request.app.state.predictor
    return {"status": "ok", "model_version": pr.model_version, "model_type": str(pr.info.get("model_type"))}


@app.post("/predict", response_model=Prediction)
def predict(job: Job, request: Request) -> dict[str, Any]:
    return _predict(request.app.state.predictor, [job])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(jobs: Annotated[list[Job], Field(min_length=1, max_length=MAX_BATCH)], request: Request) -> list[dict[str, Any]]:
    return _predict(request.app.state.predictor, jobs)
