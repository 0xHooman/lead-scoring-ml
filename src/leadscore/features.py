"""Feature engineering as a scikit-learn pipeline, so training and serving can't drift apart."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .data import ID_COLUMNS, LEAKY_COLUMNS, TARGET

CATEGORICAL = ["source", "service", "city_tier"]
SKEWED = ["first_response_min", "msgs_in", "msgs_out", "followups"]
FLAGS = ["sent_voice_note", "sent_image", "asked_price", "demo_viewed"]
CYCLICAL = ["hour", "weekday"]

FEATURES = CATEGORICAL + SKEWED + FLAGS + CYCLICAL


def _cyclical(x: pd.DataFrame) -> np.ndarray:
    """Hour 23 is next to hour 0: encode as a point on a circle, not a straight line."""
    hour = x["hour"].to_numpy(dtype=float)
    day = x["weekday"].to_numpy(dtype=float)
    return np.column_stack([
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * day / 7), np.cos(2 * np.pi * day / 7),
    ])


def _to_float(x):
    return x.astype(float)


def _cyclical_names(*_):
    return np.array(["hour_sin", "hour_cos", "day_sin", "day_cos"])


# Named functions, not lambdas, so the fitted pipeline can be saved with joblib.
def build_preprocessor(scale: bool) -> ColumnTransformer:
    skewed = [("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))]
    if scale:
        skewed.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("skewed", Pipeline(skewed), SKEWED),
        ("flags", FunctionTransformer(_to_float, feature_names_out="one-to-one"), FLAGS),
        ("cyc", FunctionTransformer(_cyclical, feature_names_out=_cyclical_names), CYCLICAL),
    ])


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Features and target, with ids and leaky columns guaranteed out."""
    banned = set(LEAKY_COLUMNS) | set(ID_COLUMNS) | {TARGET}
    assert not banned & set(FEATURES), f"banned column in FEATURES: {banned & set(FEATURES)}"
    return df[FEATURES], df[TARGET]
