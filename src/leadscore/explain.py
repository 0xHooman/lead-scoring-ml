"""Why did this lead get this score? Reason codes a salesperson can act on."""
from __future__ import annotations

import pandas as pd
from sklearn.inspection import permutation_importance

from .features import FEATURES

# What "typical" means for each feature when asking "what if this were ordinary?"
REASON_TEXT = {
    "first_response_min": ("replied fast", "slow first reply"),
    "msgs_in": ("customer is engaged", "customer has barely written"),
    "msgs_out": ("active conversation", "few messages sent"),
    "asked_price": ("asked the price", "hasn't asked the price"),
    "sent_voice_note": ("sent a voice note", "no voice note"),
    "sent_image": ("shared an image", "no image shared"),
    "demo_viewed": ("viewed a demo", "hasn't viewed a demo"),
    "followups": ("well followed up", "follow-ups off-pattern"),
    "source": ("strong lead source", "weak lead source"),
    "service": ("service converts well", "service converts less"),
    "city_tier": ("city converts well", "city converts less"),
    "hour": ("good time of day", "off-hours enquiry"),
    "weekday": ("good day of week", "weekend enquiry"),
}


def global_importance(model, X: pd.DataFrame, y: pd.Series, seed: int = 0) -> list[dict]:
    """Permutation importance on held-out data: how much ROC-AUC drops when a
    feature is shuffled. Model-agnostic and honest about correlated features."""
    r = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=5, random_state=seed, n_jobs=1)
    rows = [{"feature": f, "auc_drop": round(float(m), 4)} for f, m in zip(X.columns, r.importances_mean)]
    return sorted(rows, key=lambda d: -d["auc_drop"])


def reason_codes(model, lead: pd.DataFrame, reference: pd.DataFrame, top: int = 3) -> list[dict]:
    """Per-lead attribution by counterfactual: replace one feature at a time with
    its typical value (median / most common) and see how the probability moves.
    Positive impact = this feature is pushing the score UP for this lead."""
    base_p = float(model.predict_proba(lead[FEATURES])[0, 1])
    typical = {}
    for col in FEATURES:
        s = reference[col]
        # Numbers get the median; text and yes/no flags get the most common value.
        # Checked by kind, not by `dtype == object`, which changes across pandas versions.
        numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        typical[col] = s.median() if numeric else s.mode().iloc[0]

    out = []
    for col in FEATURES:
        what_if = lead[FEATURES].copy()
        what_if[col] = typical[col]
        if what_if[col].dtype != lead[col].dtype:
            what_if[col] = what_if[col].astype(lead[col].dtype)
        delta = base_p - float(model.predict_proba(what_if)[0, 1])
        up, down = REASON_TEXT.get(col, (col, col))
        out.append({"feature": col, "impact": round(delta, 4), "reason": up if delta > 0 else down})
    return sorted(out, key=lambda d: -abs(d["impact"]))[:top]
