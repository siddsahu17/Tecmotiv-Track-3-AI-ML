"""Streamlit test bench for the IMDX failure early-warning project.

Run:  make ui      (or: .venv/Scripts/python -m streamlit run ui/app.py)

Every number shown is read from artifacts/metrics.json, artifacts/*.json or reports/ - nothing is typed in here.
Predictions go either to the HTTP API (local `make serve`, Docker, or the Render URL) or to the model loaded
in-process through the same Predictor class the API uses.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from datetime import date, datetime, time as dtime
from pathlib import Path
from typing import Any

import altair as alt
import httpx
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    ALERT_THRESHOLD,
    ARTIFACTS_DIR,
    COST_ABSTAIN,
    COST_FN,
    COST_FP,
    FIXTURES_DIR,
    JOB_START_COLUMNS,
    MAX_BATCH,
    REPORTS_DIR,
    TS_FORMAT,
)

# Categorical slots 1-3 of the reference palette (validated set); diverging blue <-> red for signed contributions.
SPLIT_COLORS = {"time": "#257de0", "tenant": "#f47230", "random": "#00b894"}
RAISES, LOWERS = "#dc3c3d", "#257de0"
DECISION_LABEL = {1: "ALERT", 0: "OK", -1: "REVIEW"}
MODEL_LABEL = {"prior_rate": "Prior rate", "logistic_regression": "Logistic regression", "lightgbm": "LightGBM (tuned)",
               "ebm": "EBM"}

st.set_page_config(page_title="IMDX failure early warning", page_icon=":material/monitoring:", layout="wide")


# --------------------------------------------------------------------------- data
@st.cache_data
def load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def artifact(name: str) -> dict:
    return load_json(str(ARTIFACTS_DIR / name))


M = artifact("metrics.json")
INFO = artifact("model_info.json")
CATS = artifact("categories.json")
STATS = artifact("train_stats.json")
CHOSEN = M["selection"]["chosen"]


@st.cache_resource
def local_predictor():
    from src.predict import Predictor

    return Predictor(ARTIFACTS_DIR)


# --------------------------------------------------------------------------- backends
def predict_api(base: str, jobs: list[dict], batch: bool) -> tuple[Any, float, int]:
    url = base.rstrip("/") + ("/predict/batch" if batch else "/predict")
    t0 = time.perf_counter()
    r = httpx.post(url, json=jobs if batch else jobs[0], timeout=180)
    return r.json(), time.perf_counter() - t0, r.status_code


def predict_local(jobs: list[dict]) -> tuple[list[dict], float]:
    pr = local_predictor()
    df = pd.DataFrame(jobs)
    t0 = time.perf_counter()
    res = pr.predict_frame(df, with_reasons=True)
    out = [{"job_id": str(j), "p_fail": float(p), "decision": int(d), "reasons": r, "model_version": pr.model_version}
           for j, p, d, r in zip(df.get("job_id", pd.Series([None] * len(df))), res["p_fail"], res["decision"], res["reasons"])]
    return out, time.perf_counter() - t0


def run_predictions(jobs: list[dict], batch: bool) -> tuple[list[dict] | None, float, str | None]:
    """Returns (predictions, seconds, error message)."""
    if st.session_state.backend == "API":
        try:
            preds, secs = [], 0.0
            if batch:
                for i in range(0, len(jobs), MAX_BATCH):
                    body, s, code = predict_api(st.session_state.api_url, jobs[i:i + MAX_BATCH], True)
                    if code != 200:
                        return None, s, f"HTTP {code}: {json.dumps(body)[:1500]}"
                    preds += body
                    secs += s
            else:
                body, secs, code = predict_api(st.session_state.api_url, jobs, False)
                if code != 200:
                    return None, secs, f"HTTP {code}: {json.dumps(body)[:1500]}"
                preds = [body]
            return preds, secs, None
        except httpx.HTTPError as e:
            return None, 0.0, f"Could not reach {st.session_state.api_url}: {e}"
    preds, secs = predict_local(jobs)
    return preds, secs, None


# --------------------------------------------------------------------------- helpers
def fmt(x: float | None, nd: int = 4) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def reasons_chart(reasons: list[dict]) -> alt.Chart | None:
    rows = [r for r in reasons if r.get("contribution") is not None]
    if not rows:
        return None
    df = pd.DataFrame({"input": [f"{r['feature']} = {r['value']}" for r in rows],
                       "contribution": [r["contribution"] for r in rows],
                       "effect": [r["direction"] for r in rows]})
    return (alt.Chart(df).mark_bar(cornerRadiusEnd=4, height=18)
            .encode(x=alt.X("contribution:Q", title="contribution to log-odds of failure"),
                    y=alt.Y("input:N", sort=None, title=None),
                    color=alt.Color("effect:N", scale=alt.Scale(domain=["raises risk", "lowers risk"], range=[RAISES, LOWERS]),
                                    legend=alt.Legend(title=None, orient="top")),
                    tooltip=["input", alt.Tooltip("contribution:Q", format="+.4f"), "effect"])
            .properties(height=40 * len(rows) + 30))


def show_prediction(p: dict) -> None:
    d = p["decision"]
    c1, c2, c3 = st.columns(3)
    c1.metric("P(fail)", f"{p['p_fail']:.4f}")
    c2.metric("Decision", f"{d}  ({DECISION_LABEL[d]})")
    c3.metric("Alert threshold", f"{ALERT_THRESHOLD:.4f}", help="FP / (FP + FN) = 2 / 22")
    if d == -1:
        st.warning(f"**Review**: {p['reasons'][0].get('detail') or p['reasons'][0]['direction']}. The input is unlike the "
                   "training data, so the probability is not trusted.", icon=":material/help:")
    elif d == 1:
        st.error(f"**Alert**: P(fail) {p['p_fail']:.4f} > {ALERT_THRESHOLD:.4f}. Expected cost of alerting "
                 f"{COST_FP * (1 - p['p_fail']):.3f} < cost of not alerting {COST_FN * p['p_fail']:.3f}.", icon=":material/warning:")
    else:
        st.success(f"**OK**: P(fail) {p['p_fail']:.4f} <= {ALERT_THRESHOLD:.4f}.", icon=":material/check_circle:")
    st.markdown("**Top reasons** (real contributions in log-odds space of the uncalibrated model)")
    reasons_df = pd.DataFrame(p["reasons"])
    reasons_df["value"] = reasons_df["value"].astype(str)  # mixed text/number column -> text for display
    st.dataframe(reasons_df, hide_index=True, width="stretch")
    ch = reasons_chart(p["reasons"])
    if ch is not None:
        st.altair_chart(ch, width="stretch")
    with st.expander("Raw response"):
        st.json(p)


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Backend")
    st.radio("Send predictions to", ["API", "Local model"], key="backend",
             help="API = HTTP call (validation + 422 errors). Local model = same Predictor in-process, no server needed.")
    st.text_input("API base URL", "http://localhost:8000", key="api_url",
                  help="`make serve` / Docker: http://localhost:8000 . Render: https://<your-service>.onrender.com")
    if st.session_state.backend == "API" and st.button("Check /health", width="stretch"):
        try:
            r = httpx.get(st.session_state.api_url.rstrip("/") + "/health", timeout=90)
            st.success(f"HTTP {r.status_code}: {r.json()}")
        except Exception as e:  # noqa: BLE001
            st.error(f"Not reachable: {e}")
    st.divider()
    st.caption(f"Model: **{INFO['model_type']}** + calibrator **{INFO['calibrator']}**, version {INFO['model_version']}. "
               f"Trained on {INFO['trained_on']['n']:,} jobs ({INFO['trained_on']['from'][:10]} to {INFO['trained_on']['to'][:10]}).")

st.title("IMDX job-failure early warning")
tabs = st.tabs(["Overview", "Predict one job", "Batch predict", "Model comparison", "Calibration & decisions",
                "Leakage", "Drift", "EDA"])

# --------------------------------------------------------------------------- overview
with tabs[0]:
    t = M["models"][CHOSEN]["time"]["metrics"]
    always = M["models"]["prior_rate"]["time"]["metrics"]["policy_always_alert"]
    rev = M["review"]["time_june"]
    c = st.columns(5)
    c[0].metric("Shipped model", MODEL_LABEL.get(CHOSEN, CHOSEN))
    c[1].metric("June ROC AUC", fmt(t["auc"]))
    c[2].metric("June cost / job", fmt(t["cost_per_job"]), delta=f"{t['cost_per_job'] - always:+.4f} vs always alert",
                delta_color="inverse")
    c[3].metric("June Brier", fmt(t["brier"]))
    c[4].metric("June review share", f"{rev['review_rate']:.2%}")
    st.markdown(
        f"""
**What it does.** At the moment a file-transfer job starts it estimates P(fail) and decides: **1 alert**, **0 ok** or
**-1 review**, with the top 3 reasons from real feature contributions. Costs: missed failure {COST_FN}, false alarm
{COST_FP}, review {COST_ABSTAIN}, so the alert threshold is {COST_FP}/({COST_FP}+{COST_FN}) = **{ALERT_THRESHOLD:.4f}**.

**Honest result.** On the June test month the model ranks jobs better than chance (AUC {fmt(t['auc'])}) but its lowest
predicted P(fail) is {M['selection']['time_p_min']:.4f}, above the threshold, so it alerts on
{t['alert_rate']:.0%} of jobs and costs exactly what *always alert* costs ({fmt(always)}/job). With the features known at
job start, no model built here beats always-alert on this cost matrix.

**Pipeline.** One feature pipeline (`src/features.py`) -> models compared on a time split (train Jan-Apr, calibrate May,
test June), tenant-grouped folds (unseen customers) and a random split (contrast only) -> calibration chosen inside May
-> cost-derived threshold + out-of-distribution review rules (`src/decide.py`) -> FastAPI (`src/api.py`).
"""
    )

# --------------------------------------------------------------------------- predict one
PRESETS = {
    "High risk (quota warning, 18 concurrent, sftp, big zip)": dict(tenant_id="tenant_001", file_type="zip", size_mb=2048.5,
        protocol="sftp", source="api", region="eu-west-1", concurrent_jobs=18, queue_depth=120, dest_latency_ms=80,
        chunk_size_mb=16, quota_warning=1, hour=3),
    "Low risk (small csv, quiet system)": dict(tenant_id="tenant_050", file_type="csv", size_mb=25.0, protocol="https",
        source="scheduled", region="us-west-2", concurrent_jobs=4, queue_depth=60, dest_latency_ms=40, chunk_size_mb=8,
        quota_warning=0, hour=14),
    "Unseen tenant (-> review)": dict(tenant_id="tenant_999", file_type="csv", size_mb=25.0, protocol="https",
        source="api", region="eu-west-1", concurrent_jobs=4, queue_depth=60, dest_latency_ms=40, chunk_size_mb=8,
        quota_warning=0, hour=10),
    "Unseen protocol 'ftp' (-> review)": dict(tenant_id="tenant_010", file_type="json", size_mb=300.0, protocol="ftp",
        source="upload", region="us-east-1", concurrent_jobs=8, queue_depth=90, dest_latency_ms=60, chunk_size_mb=32,
        quota_warning=0, hour=9),
}
NEW = "(type a new value)"


def cat_input(label: str, col: str, default: str, container) -> str:
    opts = CATS[col] + [NEW]
    idx = opts.index(default) if default in opts else len(opts) - 1
    choice = container.selectbox(label, opts, index=idx, key=f"sel_{col}_{default}")
    if choice == NEW:
        return container.text_input(f"New {label}", value=default if default not in CATS[col] else "", key=f"new_{col}_{default}")
    return choice


with tabs[1]:
    st.caption("Fill in the 15 job-start fields. Unseen values are allowed: they give decision -1, not an error.")
    preset = st.selectbox("Start from a preset", list(PRESETS))
    P = PRESETS[preset]
    with st.form("one_job"):
        a, b, c = st.columns(3)
        job_id = a.text_input("job_id", "ui_test_1")
        tenant_id = a.text_input("tenant_id", P["tenant_id"], help=f"{len(STATS['tenants'])} tenants seen in training, "
                                 f"e.g. {STATS['tenants'][0]} ... {STATS['tenants'][-1]}")
        file_type = cat_input("file_type", "file_type", P["file_type"], a)
        protocol = cat_input("protocol", "protocol", P["protocol"], a)
        source = cat_input("source", "source", P["source"], b)
        region = cat_input("region", "region", P["region"], b)
        size_mb = b.number_input("size_mb", min_value=0.0001, value=float(P["size_mb"]), step=10.0, format="%.2f")
        chunk = b.selectbox("chunk_size_mb", [4, 8, 16, 32, 64, 128], index=[4, 8, 16, 32, 64, 128].index(P["chunk_size_mb"]),
                            help="128 was never seen in training (-> review)")
        d = c.date_input("job start date", date(2026, 7, 6))
        tm = c.time_input("job start time (UTC)", dtime(P["hour"], 15))
        concurrent = c.slider("concurrent_jobs", 0, 30, P["concurrent_jobs"], help="training range 0-20")
        queue = c.slider("queue_depth", 0, 250, P["queue_depth"], help="training range 0-150")
        latency = c.number_input("dest_latency_ms", min_value=0, value=P["dest_latency_ms"], step=10)
        quota = c.checkbox("quota_warning", value=bool(P["quota_warning"]))
        ts = datetime.combine(d, tm)
        override = st.checkbox("Override hour_of_day / day_of_week (to test the time-consistency rule)")
        o1, o2 = st.columns(2)
        hour = o1.number_input("hour_of_day", 0, 23, ts.hour, disabled=not override)
        dow = o2.number_input("day_of_week (0=Mon)", 0, 6, ts.weekday(), disabled=not override)
        submitted = st.form_submit_button("Predict", type="primary")
    if submitted:
        job = {"job_id": job_id, "tenant_id": tenant_id, "file_type": file_type, "size_mb": size_mb, "protocol": protocol,
               "source": source, "region": region, "job_start_ts": ts.strftime(TS_FORMAT),
               "hour_of_day": int(hour if override else ts.hour), "day_of_week": int(dow if override else ts.weekday()),
               "concurrent_jobs": int(concurrent), "queue_depth": int(queue), "dest_latency_ms": int(latency),
               "chunk_size_mb": int(chunk), "quota_warning": int(quota)}
        preds, secs, err = run_predictions([job], batch=False)
        st.caption(f"{st.session_state.backend} response in {secs * 1000:.0f} ms")
        if err:
            st.error(err)
        else:
            show_prediction(preds[0])
        with st.expander("Request body"):
            st.json(job)

    st.divider()
    st.subheader("Validation check (API only)")
    st.caption("Malformed input must be rejected with HTTP 422 by the API.")
    bad = st.selectbox("Send a malformed job", ["hour_of_day = 25", "size_mb = -5", "size_mb = 'abc'", "missing tenant_id"])
    if st.button("Send malformed request", disabled=st.session_state.backend != "API"):
        base = {"job_id": "bad", "tenant_id": "tenant_001", "file_type": "csv", "size_mb": 10, "protocol": "https",
                "source": "api", "region": "eu-west-1", "job_start_ts": "2026-07-06 10:00:00", "hour_of_day": 10,
                "day_of_week": 0, "concurrent_jobs": 2, "queue_depth": 30, "dest_latency_ms": 40, "chunk_size_mb": 8,
                "quota_warning": 0}
        change = {"hour_of_day = 25": {"hour_of_day": 25}, "size_mb = -5": {"size_mb": -5}, "size_mb = 'abc'": {"size_mb": "abc"}}
        body = {**base, **change.get(bad, {})}
        if bad == "missing tenant_id":
            body.pop("tenant_id")
        try:
            r = httpx.post(st.session_state.api_url.rstrip("/") + "/predict", json=body, timeout=90)
            (st.success if r.status_code == 422 else st.error)(f"HTTP {r.status_code}")
            st.json(r.json())
        except httpx.HTTPError as e:
            st.error(f"Not reachable: {e}")

# --------------------------------------------------------------------------- batch
with tabs[2]:
    st.caption(f"Upload a CSV with the 15 job-start columns (extra columns are ignored), or use the test fixture. "
               f"Sent to /predict/batch in chunks of {MAX_BATCH:,}.")
    up = st.file_uploader("CSV file", type="csv")
    use_fixture = st.checkbox("Use tests/fixtures/fake_future.csv (1,000 shifted June jobs + 6 edge cases)", value=up is None)
    only_valid = st.checkbox("API: send only rows the API can accept (missing values / bad timestamps are listed separately)",
                             value=True, help="The API validates the whole batch: one malformed row makes it a 422. "
                             "The CLI (`make predict`) and 'Local model' instead give such rows decision -1.")
    if st.button("Run batch", type="primary"):
        src = up if up is not None else (FIXTURES_DIR / "fake_future.csv" if use_fixture else None)
        if src is None:
            st.warning("Upload a file or tick the fixture box.")
        else:
            raw = pd.read_csv(src, dtype=str)
            cols = [c for c in JOB_START_COLUMNS if c in raw.columns]
            df = raw[cols].copy()
            for c in ("size_mb",):
                if c in df:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
            for c in ("hour_of_day", "day_of_week", "concurrent_jobs", "queue_depth", "dest_latency_ms", "chunk_size_mb", "quota_warning"):
                if c in df:
                    df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
            if st.session_state.backend == "API" and only_valid:
                ts_ok = pd.to_datetime(df.get("job_start_ts"), format=TS_FORMAT, errors="coerce").notna()
                ok_rows = df.notna().all(axis=1) & ts_ok & (len(cols) == len(JOB_START_COLUMNS))
                if (~ok_rows).any():
                    st.warning(f"{int((~ok_rows).sum())} row(s) not sent (the API would answer 422 for the batch):")
                    st.dataframe(raw[~ok_rows], hide_index=True, width="stretch")
                df = df[ok_rows]
            jobs = json.loads(df.to_json(orient="records"))
            preds, secs, err = run_predictions(jobs, batch=True)
            if err:
                st.error(err)
                st.info("The API rejects a whole batch with 422 if any row is malformed (e.g. a bad timestamp). "
                        "Use 'Local model' to see per-row review decisions instead, like `make predict` does.")
            else:
                out = pd.DataFrame({"job_id": [p["job_id"] for p in preds], "p_fail": [p["p_fail"] for p in preds],
                                    "decision": [p["decision"] for p in preds],
                                    "first reason": [f"{p['reasons'][0]['feature']}: {p['reasons'][0]['direction']}" for p in preds]})
                counts = out["decision"].map(DECISION_LABEL).value_counts().reindex(["ALERT", "OK", "REVIEW"], fill_value=0)
                k = st.columns(4)
                k[0].metric("Rows", f"{len(out):,}")
                k[1].metric("Alert / OK / Review", f"{counts['ALERT']} / {counts['OK']} / {counts['REVIEW']}")
                k[2].metric("Time", f"{secs:.3f} s")
                k[3].metric("Mean P(fail)", f"{out['p_fail'].mean():.4f}")
                hist = (alt.Chart(out).mark_bar(color=SPLIT_COLORS["time"], cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                        .encode(x=alt.X("p_fail:Q", bin=alt.Bin(maxbins=40), title="predicted P(fail)",
                                        scale=alt.Scale(domain=[0, max(0.6, float(out['p_fail'].max()))])),
                                y=alt.Y("count():Q", title="jobs"), tooltip=[alt.Tooltip("count():Q", title="jobs")]))
                rule = alt.Chart(pd.DataFrame({"x": [ALERT_THRESHOLD]})).mark_rule(strokeDash=[4, 3], color="#555").encode(x="x:Q")
                st.altair_chart((hist + rule).properties(title=f"P(fail) distribution (dashed = alert threshold {ALERT_THRESHOLD:.4f})"),
                                width="stretch")
                st.dataframe(out, hide_index=True, width="stretch", height=380)
                st.download_button("Download predictions (job_id, p_fail, decision)",
                                   out[["job_id", "p_fail", "decision"]].to_csv(index=False), "pred.csv", "text/csv")

# --------------------------------------------------------------------------- model comparison
with tabs[3]:
    rows = []
    for m, by in M["models"].items():
        for s, v in by.items():
            x = v["metrics"]
            rows.append({"model": MODEL_LABEL.get(m, m), "split": s, "AUC": x["auc"], "PR-AUC": x["pr_auc"], "Brier": x["brier"],
                         "ECE": x["ece"], "LogLoss": x["log_loss"], "Cost/job": x["cost_per_job"], "Alert rate": x["alert_rate"],
                         "Always alert": x["policy_always_alert"], "Never alert": x["policy_never_alert"]})
    comp = pd.DataFrame(rows)
    st.caption("time = train Jan-Apr, test June (primary). tenant = GroupKFold(5) on tenant_id, every test tenant unseen "
               "(AUC = mean over folds). random = stratified 80/20 (contrast only). Uncalibrated probabilities.")

    def grouped(metric: str, title: str, domain: list[float] | None = None) -> alt.Chart:
        base = alt.Chart(comp[comp["model"] != "Prior rate"] if metric == "AUC" else comp)
        return (base.mark_bar(cornerRadiusEnd=4)
                .encode(y=alt.Y("model:N", title=None, sort=list(MODEL_LABEL.values())),
                        yOffset=alt.YOffset("split:N", sort=["time", "tenant", "random"]),
                        x=alt.X(f"{metric}:Q", title=title, scale=alt.Scale(domain=domain, zero=domain is None)),
                        color=alt.Color("split:N", scale=alt.Scale(domain=list(SPLIT_COLORS), range=list(SPLIT_COLORS.values())),
                                        legend=alt.Legend(title="split", orient="top")),
                        tooltip=["model", "split", alt.Tooltip(f"{metric}:Q", format=".4f")])
                .properties(height=260))

    c1, c2 = st.columns(2)
    auc_hi = float(comp.loc[comp["model"] != "Prior rate", "AUC"].max())
    cost_lo, cost_hi = float(comp["Cost/job"].min()), float(comp["Cost/job"].max())
    c1.altair_chart(grouped("AUC", "ROC AUC (prior rate = 0.5, not shown)", [0.5, round(auc_hi + 0.02, 2)]), width="stretch")
    c2.altair_chart(grouped("Cost/job", "expected cost per job (lower is better)",
                            [round(cost_lo - 0.05, 2), round(cost_hi + 0.02, 2)]), width="stretch")
    sel = M["selection"]
    boot = sel["cost_vs_always_alert"]
    st.markdown(f"**Chosen: {MODEL_LABEL.get(CHOSEN, CHOSEN)}** - lowest June cost, AUC breaks ties (ranking: "
                f"{' > '.join(MODEL_LABEL.get(r, r) for r in sel['ranking'])}). Cost vs always alert: {boot['mean_diff']:+.4f}/job, "
                f"95% bootstrap CI [{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}] -> "
                + ("clearly better." if sel["clearly_beats_always_alert"] else "**not better than always alert**."))
    st.dataframe(comp.round(4), hide_index=True, width="stretch")

    st.subheader("Random split vs reality: tenant memorisation")
    tm = M["tenant_memorisation"]
    st.dataframe(pd.DataFrame([{"LightGBM WITH tenant_id": "random split (tenants shared)", **tm["random"]},
                               {"LightGBM WITH tenant_id": "tenant split (tenants unseen)", **tm["tenant"]}]).round(4),
                 hide_index=True, width="stretch")
    st.subheader("LightGBM tuning")
    tun = M["tuning"]
    st.caption(f"{len(tun['trials'])} seeded configurations, fit Jan-Mar (n = {tun['train_rows']:,}), early stopping on April "
               f"log loss (n = {tun['val_rows']:,}). Best trial {tun['best_trial']}: "
               + ", ".join(f"{k}={v}" for k, v in tun["best_params"].items()))
    trials = pd.DataFrame(tun["trials"])
    st.altair_chart(alt.Chart(trials).mark_circle(size=90, color=SPLIT_COLORS["time"])
                    .encode(x=alt.X("val_log_loss:Q", scale=alt.Scale(zero=False), title="April log loss (lower is better)"),
                            y=alt.Y("val_auc:Q", scale=alt.Scale(zero=False), title="April AUC"),
                            tooltip=list(trials.columns)).properties(height=280), width="stretch")
    with st.expander("Full results report (reports/results.md)"):
        st.markdown((REPORTS_DIR / "results.md").read_text(encoding="utf-8").replace("![Reliability diagram](reliability.png)", ""))

# --------------------------------------------------------------------------- calibration & decisions
with tabs[4]:
    a, b = st.columns([1.1, 1])
    a.image(str(REPORTS_DIR / "reliability.png"), caption="Reliability on June (trained Jan-Apr, calibrated on May)")
    crow = []
    for m, cinfo in M["calibration"].items():
        for meth, j in cinfo["june"].items():
            mc = cinfo["may_cv"][meth]
            crow.append({"model": MODEL_LABEL.get(m, m), "method": meth + (" (chosen)" if meth == cinfo["chosen_calibrator"] else ""),
                         "May CV Brier": mc["cv_brier"], "May CV gain (SE)": f"{mc['improvement_vs_none']:+.5f} ({mc['se']:.5f})",
                         "June Brier": j["brier"], "June ECE": j["ece"], "June cost/job": j["cost_per_job"], "June alert rate": j["alert_rate"]})
    b.markdown("**Calibration** - chosen inside May (5-fold CV, must beat 'none' by > 2 SE).")
    b.dataframe(pd.DataFrame(crow).round(5), hide_index=True, width="stretch")

    st.subheader("Decision rule from the costs")
    fp = st.slider("False-alarm cost (FP)", 1, 10, COST_FP)
    fn = st.slider("Missed-failure cost (FN)", 5, 50, COST_FN)
    thr = fp / (fp + fn)
    st.markdown(f"Expected costs: alert = {fp}(1-p), ok = {fn}p, review = {COST_ABSTAIN}. Alert when p > {fp}/({fp}+{fn}) = "
                f"**{thr:.4f}**. Review never wins on cost (min(alert, ok) <= {fp} {'<' if fp < COST_ABSTAIN else '>='} {COST_ABSTAIN})"
                + ("" if fp < COST_ABSTAIN else " - with this FP cost, review can be cheaper than alerting!") + ".")
    pgrid = pd.DataFrame({"p": [i / 200 for i in range(0, 101)]})
    lines = pd.concat([pgrid.assign(action="alert", cost=lambda d: fp * (1 - d.p)),
                       pgrid.assign(action="ok", cost=lambda d: fn * d.p),
                       pgrid.assign(action="review", cost=float(COST_ABSTAIN))])
    cost_lines = (alt.Chart(lines).mark_line(strokeWidth=2)
                  .encode(x=alt.X("p:Q", title="P(fail)"), y=alt.Y("cost:Q", title="expected cost"),
                          color=alt.Color("action:N", scale=alt.Scale(domain=["alert", "ok", "review"],
                                                                      range=[SPLIT_COLORS["time"], SPLIT_COLORS["tenant"], SPLIT_COLORS["random"]]),
                                          legend=alt.Legend(orient="top")),
                          tooltip=["action", alt.Tooltip("p:Q", format=".3f"), alt.Tooltip("cost:Q", format=".3f")]))
    thr_rule = alt.Chart(pd.DataFrame({"x": [thr]})).mark_rule(strokeDash=[4, 3], color="#555").encode(x="x:Q")
    st.altair_chart((cost_lines + thr_rule).properties(height=280), width="stretch")
    st.caption(f"The shipped threshold is computed from config (FP={COST_FP}, FN={COST_FN}) = {ALERT_THRESHOLD:.4f}; the sliders are for exploration only.")

    st.subheader("Review (abstain) rule - measured")
    labels = {"time_june": "June test", "tenant_folds_unseen_tenant_rule_on": "Tenant folds, unseen-tenant rule ON",
              "tenant_folds_unseen_tenant_rule_off": "Tenant folds, unseen-tenant rule OFF"}
    st.dataframe(pd.DataFrame([{"evaluation": labels[k], "n": v["n"], "review share": f"{v['review_rate']:.2%}",
                                "cost/job with rule": v["cost_with_rule"], "cost/job without": v["cost_without_rule"],
                                "rules fired first": ", ".join(f"{r} {n}" for r, n in v["first_rule_counts"].items())}
                               for k, v in M["review"].items()]).round(4), hide_index=True, width="stretch")

# --------------------------------------------------------------------------- leakage
with tabs[5]:
    L = M.get("leakage_demo")
    if L:
        ldf = pd.DataFrame(L["variants"])
        st.caption(f"Same LightGBM, {L['split']} split (test n = {L['n_test']:,}). Always alert costs {L['always_alert_cost']:.4f}/job.")
        st.altair_chart(alt.Chart(ldf).mark_bar(cornerRadiusEnd=4, color=SPLIT_COLORS["tenant"], height=22)
                        .encode(x=alt.X("auc:Q", title="ROC AUC", scale=alt.Scale(domain=[0.5, 1.0])),
                                y=alt.Y("variant:N", sort=None, title=None),
                                tooltip=["variant", alt.Tooltip("auc:Q", format=".4f"), alt.Tooltip("cost_per_job:Q", format=".4f")])
                        .properties(height=140), width="stretch")
        st.dataframe(ldf.round(4), hide_index=True, width="stretch")
    from src.leakage_demo import WHY_EXCLUDED

    st.subheader("Excluded columns and why")
    st.dataframe(pd.DataFrame([{"column": k, "why excluded": v} for k, v in WHY_EXCLUDED.items()]), hide_index=True, width="stretch")
    st.info("Least obvious leak: partial_bytes_transferred - harmless-looking alone, but divided by size_mb it equals 1.0 "
            "exactly for every successful job (details in reports/leakage_demo.md).")

# --------------------------------------------------------------------------- drift
IMG = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


def show_md_with_images(md: str, base: Path) -> None:
    parts = IMG.split(md)  # text, path, text, path, ...
    for i, part in enumerate(parts):
        if i % 2 == 0:
            if part.strip():
                st.markdown(part)
        else:
            p = base / part
            if p.exists():
                st.image(str(p))


with tabs[6]:
    reports = sorted(REPORTS_DIR.glob("drift_*.md"))
    choice = st.selectbox("Drift report", [r.name for r in reports])
    show_md_with_images((REPORTS_DIR / choice).read_text(encoding="utf-8"), REPORTS_DIR)
    st.divider()
    st.subheader("Run the drift report on your own batch")
    st.caption("Needs data/train.csv locally. Runs `drift_report.py --train data/train.csv --batch <your csv>`.")
    dup = st.file_uploader("Unlabeled batch CSV", type="csv", key="drift_up")
    if dup is not None and st.button("Run drift report"):
        if not (ROOT / "data" / "train.csv").exists():
            st.error("data/train.csv not found - the drift report compares against the training data.")
        else:
            with tempfile.TemporaryDirectory() as td:
                bp, op = Path(td) / "batch.csv", Path(td) / "drift_ui_upload.md"
                bp.write_bytes(dup.getvalue())
                r = subprocess.run([sys.executable, "drift_report.py", "--train", "data/train.csv", "--batch", str(bp),
                                    "--out", str(op)], cwd=ROOT, capture_output=True, text=True)
                st.code(r.stdout + r.stderr)
                if op.exists():
                    show_md_with_images(op.read_text(encoding="utf-8"), REPORTS_DIR)

# --------------------------------------------------------------------------- EDA
with tabs[7]:
    eda = (REPORTS_DIR / "eda.md").read_text(encoding="utf-8")
    sections = re.split(r"\n(?=## )", eda)
    names = [s.splitlines()[0].lstrip("# ").strip() for s in sections]
    pick = st.selectbox("Section", names, index=min(1, len(names) - 1))
    show_md_with_images(sections[names.index(pick)], REPORTS_DIR)
