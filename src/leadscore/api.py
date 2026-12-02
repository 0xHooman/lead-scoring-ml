"""Score a lead over HTTP.

    uvicorn leadscore.api:app --reload
    curl -X POST localhost:8000/score -H 'content-type: application/json' -d '{"source":"ctwa_ad", ...}'
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .data import CITY_TIERS, SERVICES, SOURCES
from .explain import reason_codes

MODEL_PATH = Path(os.environ.get("LEADSCORE_MODEL", Path(__file__).resolve().parents[2] / "artifacts" / "model.joblib"))


class Lead(BaseModel):
    source: Literal[tuple(SOURCES)]  # type: ignore[valid-type]
    service: Literal[tuple(SERVICES)]  # type: ignore[valid-type]
    city_tier: Literal[tuple(CITY_TIERS)]  # type: ignore[valid-type]
    hour: int = Field(ge=0, le=23)
    weekday: int = Field(ge=0, le=6, description="0 = Monday")
    first_response_min: float = Field(ge=0)
    msgs_in: int = Field(ge=0)
    msgs_out: int = Field(ge=0)
    sent_voice_note: bool = False
    sent_image: bool = False
    asked_price: bool = False
    demo_viewed: bool = False
    followups: int = Field(ge=0, default=0)


class Score(BaseModel):
    probability: float
    band: Literal["hot", "warm", "cold"]
    reasons: list[dict]


@lru_cache(maxsize=1)
def _bundle():
    return joblib.load(MODEL_PATH)


def band(p: float) -> str:
    return "hot" if p >= 0.35 else "warm" if p >= 0.15 else "cold"


app = FastAPI(title="Lead scoring", version="1.0.0")


@app.get("/health")
def health() -> dict:
    return {"ok": MODEL_PATH.exists()}


@app.post("/score", response_model=Score)
def score(lead: Lead) -> Score:
    b = _bundle()
    row = pd.DataFrame([lead.model_dump()])
    p = float(b["model"].predict_proba(row)[0, 1])
    return Score(probability=round(p, 4), band=band(p), reasons=reason_codes(b["model"], row, b["reference"]))
