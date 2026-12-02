"""Synthetic CRM leads with realistic, learnable conversion signals.

Real customer data never leaves a CRM, so this generator stands in for it. The
signals are modelled on how WhatsApp-first sales actually behave:

* speed matters - a reply within minutes converts far better than one hours later
* engagement matters - customers who send voice notes or ask the price are warm
* source matters - click-to-WhatsApp ad leads convert better than bulk imports
* there are diminishing returns and interactions (a fast reply helps an ad lead
  more than an imported one), so a linear model is a fair baseline but not the ceiling

It also plants a LEAKAGE TRAP: `stage_at_export` is written after the outcome
is known (paid customers sit in "payment received"). A model that uses it looks
brilliant offline and is useless in production. The pipeline must exclude it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SOURCES = ["ctwa_ad", "website", "referral", "cold_call", "csv_import"]
SERVICES = ["audio_ad", "video_ad", "jingle", "ai_video", "voice_over"]
CITY_TIERS = ["tier1", "tier2", "tier3"]

LEAKY_COLUMNS = ["stage_at_export"]
ID_COLUMNS = ["lead_id", "created_at"]
TARGET = "converted"


def make_leads(n: int = 20_000, seed: int = 7, start: str = "2026-01-01", days: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    created_at = pd.Timestamp(start) + pd.to_timedelta(rng.uniform(0, days, n), unit="D")
    source = rng.choice(SOURCES, n, p=[0.55, 0.12, 0.08, 0.10, 0.15])
    service = rng.choice(SERVICES, n, p=[0.35, 0.25, 0.15, 0.15, 0.10])
    city_tier = rng.choice(CITY_TIERS, n, p=[0.3, 0.45, 0.25])

    # Hour the lead first wrote in: evening-heavy, as WhatsApp traffic is.
    hour = (rng.normal(19, 4, n) % 24).astype(int)
    weekday = created_at.dayofweek.to_numpy()

    # First-response time in minutes: log-normal, slower at night and for imports.
    night = (hour < 8) | (hour >= 23)
    base = rng.lognormal(mean=2.3, sigma=1.1, size=n)
    first_response_min = base * np.where(night, 6, 1) * np.where(source == "csv_import", 4, 1)

    msgs_in = rng.poisson(np.where(source == "csv_import", 1.5, 5), n)
    msgs_out = msgs_in + rng.poisson(2, n)
    sent_voice_note = rng.random(n) < np.where(source == "ctwa_ad", 0.30, 0.12)
    sent_image = rng.random(n) < 0.20
    asked_price = rng.random(n) < (0.15 + 0.04 * np.minimum(msgs_in, 10))
    followups = rng.poisson(1.5, n)
    demo_viewed = rng.random(n) < (0.10 + 0.25 * asked_price)

    # ---- the hidden truth: log-odds of converting -----------------------------
    src_effect = {"ctwa_ad": 0.6, "website": 0.3, "referral": 1.0, "cold_call": -0.4, "csv_import": -1.2}
    svc_effect = {"audio_ad": 0.2, "video_ad": 0.0, "jingle": 0.1, "ai_video": -0.2, "voice_over": 0.3}
    tier_effect = {"tier1": 0.1, "tier2": 0.2, "tier3": -0.1}

    speed = -0.55 * np.log1p(first_response_min)                        # faster reply, better odds
    speed_x_ad = np.where(source == "ctwa_ad", -0.25 * np.log1p(first_response_min), 0)  # matters more for ad leads
    engagement = 0.9 * np.log1p(msgs_in) - 0.12 * np.maximum(msgs_in - 12, 0)  # diminishing, then fatigue
    followup_curve = 0.35 * np.minimum(followups, 3) - 0.25 * np.maximum(followups - 4, 0)  # 3 helps, 8 annoys

    logit = (
        -2.4
        + np.vectorize(src_effect.get)(source)
        + np.vectorize(svc_effect.get)(service)
        + np.vectorize(tier_effect.get)(city_tier)
        + speed + speed_x_ad + engagement + followup_curve
        + 0.8 * sent_voice_note + 0.2 * sent_image + 1.1 * asked_price + 0.7 * demo_viewed
        + np.where(weekday >= 5, -0.15, 0.0)
    )
    p = 1 / (1 + np.exp(-logit))
    converted = rng.random(n) < p

    # Leakage trap: a stage written AFTER the outcome is known.
    stage_at_export = np.where(
        converted,
        rng.choice(["payment_received", "order_complete"], n),
        rng.choice(["new", "contacted", "follow_up", "lost"], n),
    )

    df = pd.DataFrame({
        "lead_id": [f"L{i:06d}" for i in range(n)],
        "created_at": created_at,
        "source": source,
        "service": service,
        "city_tier": city_tier,
        "hour": hour,
        "weekday": weekday,
        "first_response_min": first_response_min.round(1),
        "msgs_in": msgs_in,
        "msgs_out": msgs_out,
        "sent_voice_note": sent_voice_note,
        "sent_image": sent_image,
        "asked_price": asked_price,
        "demo_viewed": demo_viewed,
        "followups": followups,
        "stage_at_export": stage_at_export,
        TARGET: converted.astype(int),
    })
    return df.sort_values("created_at").reset_index(drop=True)


def time_split(df: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on the past, test on the future - the way the model will be used.
    A random split leaks future patterns into training and flatters the score."""
    cut = df["created_at"].quantile(1 - test_fraction)
    return df[df["created_at"] < cut].copy(), df[df["created_at"] >= cut].copy()
