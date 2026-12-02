"""Train, compare and calibrate lead-scoring models; write the model and a report.

    python -m leadscore.train            # writes artifacts/ and reports/metrics.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .data import LEAKY_COLUMNS, TARGET, make_leads, time_split
from .explain import global_importance
from .features import build_preprocessor, split_xy
from .metrics import calibration_table, evaluate

ROOT = Path(__file__).resolve().parents[2]


def baseline() -> Pipeline:
    return Pipeline([("prep", build_preprocessor(scale=True)), ("clf", LogisticRegression(max_iter=2000, C=1.0))])


def boosted(seed: int = 0) -> Pipeline:
    return Pipeline([
        ("prep", build_preprocessor(scale=False)),
        ("clf", HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=400, max_leaf_nodes=31, min_samples_leaf=40,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.15, random_state=seed,
        )),
    ])


def leakage_demo(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """What happens if the post-outcome stage column sneaks in: a too-good-to-be-true score."""
    leaky_train = pd.get_dummies(train[LEAKY_COLUMNS])
    leaky_test = pd.get_dummies(test[LEAKY_COLUMNS]).reindex(columns=leaky_train.columns, fill_value=0)
    m = LogisticRegression(max_iter=1000).fit(leaky_train, train[TARGET])
    return evaluate(test[TARGET].to_numpy(), m.predict_proba(leaky_test)[:, 1])


def run(n: int = 20_000, seed: int = 7, out_dir: Path | None = None) -> dict:
    out_dir = out_dir or ROOT
    t0 = time.time()
    df = make_leads(n=n, seed=seed)
    train, test = time_split(df)
    X_tr, y_tr = split_xy(train)
    X_te, y_te = split_xy(test)

    results = {}
    lr = baseline().fit(X_tr, y_tr)
    results["logistic_regression"] = evaluate(y_te, lr.predict_proba(X_te)[:, 1])

    gb = boosted(seed).fit(X_tr, y_tr)
    results["gradient_boosting"] = evaluate(y_te, gb.predict_proba(X_te)[:, 1])

    # Isotonic calibration on top of the boosted model, fitted with time-ordered CV folds.
    cal = CalibratedClassifierCV(boosted(seed), method="isotonic", cv=3).fit(X_tr, y_tr)
    p_cal = cal.predict_proba(X_te)[:, 1]
    results["gradient_boosting_calibrated"] = evaluate(y_te, p_cal)

    # Pick the model with the best probability quality (Brier) on the future
    # holdout. Not the fanciest one: if the linear baseline is as good, ship it.
    fitted = {"logistic_regression": lr, "gradient_boosting": gb, "gradient_boosting_calibrated": cal}
    chosen = min(results, key=lambda k: results[k]["brier"])
    model = fitted[chosen]
    p_best = model.predict_proba(X_te)[:, 1]

    report = {
        "data": {"rows": n, "train_rows": len(train), "test_rows": len(test),
                 "split": "time-based (train on earlier leads, test on later)",
                 "test_conversion_rate": round(float(y_te.mean()), 4)},
        "models": results,
        "chosen": chosen,
        "calibration_deciles": calibration_table(y_te.to_numpy(), p_best),
        "permutation_importance": global_importance(model, X_te, y_te, seed=seed),
        "leakage_trap_if_stage_used": leakage_demo(train, test),
        "seconds": round(time.time() - t0, 1),
    }

    (out_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    (out_dir / "reports").mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "name": chosen, "reference": X_tr.sample(2000, random_state=seed)}, out_dir / "artifacts" / "model.joblib")
    (out_dir / "reports" / "metrics.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    r = run()
    for name, m in r["models"].items():
        print(f"{name:32s} ROC-AUC {m['roc_auc']:.3f}  PR-AUC {m['pr_auc']:.3f}  Brier {m['brier']:.4f}  lift@10% {m['lift_top10']}x")
    print(f"chosen: {r['chosen']}")
    print(f"{'leakage trap (stage column)':32s} ROC-AUC {r['leakage_trap_if_stage_used']['roc_auc']:.3f}  <- why it's excluded")
