"""FastAPI service. Run from the project root:  uvicorn api.main:app --reload"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.explain import top_reasons
from src.features import build_features

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_dir = Path(os.getenv("MODEL_DIR", "models"))
    try:
        state["model"] = joblib.load(model_dir / "model.joblib")
        state["meta"] = json.loads((model_dir / "metadata.json").read_text())
    except FileNotFoundError as exc:
        raise RuntimeError(f"No trained model in '{model_dir}'. Run `python -m src.train` first.") from exc
    yield
    state.clear()


app = FastAPI(title="Fraud detection API", version="1.0.0", lifespan=lifespan)

# Let the React frontend call this API from the browser. For production, set CORS_ORIGINS to your
# frontend address, e.g. CORS_ORIGINS=https://fraud-check.vercel.app (comma-separate several).
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class Transaction(BaseModel):
    step: int = Field(ge=1, le=10_000, description="Hour since the start of the data (1-743 in PaySim)")
    type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    amount: float = Field(ge=0)
    oldbalanceOrg: float = Field(ge=0, description="Sender balance before")
    newbalanceOrig: float = Field(ge=0, description="Sender balance after")
    oldbalanceDest: float = Field(ge=0, description="Receiver balance before")
    newbalanceDest: float = Field(ge=0, description="Receiver balance after")

    model_config = {"json_schema_extra": {"example": {
        "step": 3, "type": "TRANSFER", "amount": 450000.0,
        "oldbalanceOrg": 450000.0, "newbalanceOrig": 0.0,
        "oldbalanceDest": 0.0, "newbalanceDest": 0.0}}}


class Reason(BaseModel):
    feature: str
    value: float
    impact: float
    direction: Literal["raises_risk", "lowers_risk"]
    explanation: str


class Prediction(BaseModel):
    fraud_probability: Optional[float]
    decision: Literal["flag", "approve"]
    threshold: float
    in_scope: bool
    note: Optional[str] = None
    top_reasons: list[Reason]


@app.get("/health")
def health():
    meta = state.get("meta", {})
    return {"status": "ok", "trained_at": meta.get("trained_at"), "data_source": meta.get("data_source"),
            "threshold": meta.get("threshold")}


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction):
    if "model" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    meta = state["meta"]
    threshold = meta["threshold"]

    if tx.type not in meta["scope_types"]:
        return Prediction(
            fraud_probability=None, decision="approve", threshold=threshold, in_scope=False,
            note=f"{tx.type} transactions are out of scope: fraud only occurs in {', '.join(meta['scope_types'])}.",
            top_reasons=[])

    X = build_features(pd.DataFrame([tx.model_dump()]))
    proba = float(state["model"].predict_proba(X)[0, 1])
    reasons = top_reasons(state["model"], X, k=3, best_iteration=meta["best_iteration"])
    return Prediction(
        fraud_probability=round(proba, 4),
        decision="flag" if proba >= threshold else "approve",
        threshold=threshold, in_scope=True, top_reasons=reasons)
