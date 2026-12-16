"""FastAPI service for the Order Intelligence system (Part E task 1).

Run locally from the repository root:
    PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000

Both models are loaded ONCE at start-up from models/. Each saved pipeline starts
with FunctionTransformer(build_features, kw_args={"freq_counts": ...}), so the
API transforms requests with exactly the code and the training-set frequency
counts used in training: no training-serving skew, and nothing is recomputed
from request data.
"""
import hashlib
import json
import time
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from mlops.monitoring import Monitor, log_prediction
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RAW_INPUT_COLUMNS

STATE: dict = {}
monitor = Monitor()


def _version(path: str) -> str:
    """Model version = first 12 hex characters of the file's SHA-256."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Models are loaded from this repository only (never load a pickle from an untrusted source).
    STATE["eta"] = joblib.load("models/eta_pipeline.joblib")
    STATE["cancel"] = joblib.load("models/cancel_pipeline.joblib")
    STATE["threshold"] = json.load(open("models/cancel_threshold.json"))["threshold"]
    STATE["eta_version"] = "eta-" + _version("models/eta_pipeline.joblib")
    STATE["cancel_version"] = "cancel-" + _version("models/cancel_pipeline.joblib")
    yield
    STATE.clear()


app = FastAPI(title="Order Intelligence API", version="1.0.0", lifespan=lifespan)


class Order(BaseModel):
    """One order as known at the moment it is placed (leak-free inputs only)."""
    restaurant_id: int = Field(ge=1, le=240)
    order_ts: str = Field(pattern=r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}(:\d{2})?$", examples=["2026-03-14 20:15"])
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1, le=60)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0, le=50)
    rider_load: int = Field(ge=0, le=20)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def _frame(order: Order) -> pd.DataFrame:
    return pd.DataFrame([order.model_dump()])[RAW_INPUT_COLUMNS]


@app.get("/")
def root():
    return {"message": "Welcome to the Order Intelligence API. See /docs for the endpoints."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {
        "models": {
            "eta": {"name": "Lasso regression pipeline (build_features -> preprocessing -> Lasso)",
                    "version": STATE["eta_version"]},
            "cancel_risk": {"name": "Logistic regression pipeline (build_features -> preprocessing -> LogisticRegression)",
                            "version": STATE["cancel_version"], "threshold": STATE["threshold"]},
            "support_assistant": {"llm": "deterministic stub (see README)", "retriever": "hybrid BM25 + TF-IDF (RRF)"},
        },
        "request_fields": RAW_INPUT_COLUMNS,
        "model_features": {"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES},
        "excluded_columns": ["order_id", "customer_id", "prep_time_min", "delivery_time_min", "cancelled",
                             "refund_issued"],
        "monitoring": monitor.snapshot(),
    }


@app.post("/predict/eta")
def predict_eta(order: Order):
    start = time.perf_counter()
    eta = float(STATE["eta"].predict(_frame(order))[0])
    latency = (time.perf_counter() - start) * 1000
    monitor.record(latency)
    # "confidence" for ETA: the typical error (test RMSE, minutes) around the estimate
    log_prediction("/predict/eta", STATE["eta_version"], round(eta, 3), {"plus_minus_min": 5.56}, latency)
    return {"eta_minutes": eta, "model_version": STATE["eta_version"]}


@app.post("/predict/cancel-risk")
def predict_cancel(order: Order):
    start = time.perf_counter()
    p = float(STATE["cancel"].predict_proba(_frame(order))[0, 1])
    flag = int(p >= STATE["threshold"])
    latency = (time.perf_counter() - start) * 1000
    monitor.record(latency, flagged=flag)
    log_prediction("/predict/cancel-risk", STATE["cancel_version"], {"probability": round(p, 6), "flag": flag},
                   round(max(p, 1 - p), 6), latency)
    return {"cancel_probability": p, "flag": flag, "threshold": STATE["threshold"],
            "model_version": STATE["cancel_version"]}


@app.post("/support/ask")
def support(q: Question):
    from app.assistant import support_ask   # imported lazily so the models start even if the index is absent
    start = time.perf_counter()
    try:
        result = support_ask(q.question)
    except Exception:  # e.g. the Chroma store was not built in this environment
        from app.assistant import REFUSAL
        result = {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": {"error": "assistant unavailable"}}
    latency = (time.perf_counter() - start) * 1000
    monitor.record(latency)
    log_prediction("/support/ask", "assistant-stub-v1", {"refused": result["refused"], "sources": result["sources"]},
                   None, latency)
    return result
