import numpy as np
import pytest

from leadscore.data import LEAKY_COLUMNS, make_leads, time_split
from leadscore.features import FEATURES, split_xy
from leadscore.metrics import calibration_table, capture_at, lift_at
from leadscore.train import run


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    return run(n=6000, seed=3, out_dir=tmp_path_factory.mktemp("out"))


def test_generator_is_deterministic():
    a, b = make_leads(500, seed=1), make_leads(500, seed=1)
    assert a.equals(b)


def test_time_split_never_trains_on_the_future():
    train, test = time_split(make_leads(2000))
    assert train["created_at"].max() < test["created_at"].min()


def test_leaky_and_id_columns_are_not_features():
    assert not set(LEAKY_COLUMNS) & set(FEATURES)
    X, _ = split_xy(make_leads(100))
    assert "stage_at_export" not in X.columns and "lead_id" not in X.columns


def test_lift_and_capture_on_a_perfect_ranking():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.linspace(1, 0, 10)
    assert lift_at(y, p, 0.2) == pytest.approx(5.0)
    assert capture_at(y, p, 0.2) == pytest.approx(1.0)


def test_calibration_table_covers_every_row():
    rows = calibration_table(np.random.default_rng(0).integers(0, 2, 1000), np.random.default_rng(1).random(1000))
    assert sum(r["n"] for r in rows) == 1000


def test_chosen_model_has_the_best_brier(report):
    best = min(report["models"].values(), key=lambda m: m["brier"])
    assert report["models"][report["chosen"]] == best


def test_model_learns_real_signal(report):
    m = report["models"][report["chosen"]]
    assert m["roc_auc"] > 0.75
    assert m["lift_top10"] > 2


def test_calibration_improves_or_holds_brier(report):
    raw = report["models"]["gradient_boosting"]["brier"]
    cal = report["models"]["gradient_boosting_calibrated"]["brier"]
    assert cal <= raw + 0.002


def test_leakage_trap_is_suspiciously_perfect(report):
    # The post-outcome column scores near-perfectly offline - the classic leakage tell.
    assert report["leakage_trap_if_stage_used"]["roc_auc"] > 0.99


def test_reply_speed_matters(report):
    top = [r["feature"] for r in report["permutation_importance"][:5]]
    assert "first_response_min" in top
