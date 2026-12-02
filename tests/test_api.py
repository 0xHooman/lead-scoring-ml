import importlib

import pytest
from fastapi.testclient import TestClient

from leadscore.train import run


@pytest.fixture(scope="module")
def client(tmp_path_factory, monkeypatch_module):
    out = tmp_path_factory.mktemp("api")
    run(n=4000, seed=5, out_dir=out)
    monkeypatch_module.setenv("LEADSCORE_MODEL", str(out / "artifacts" / "model.joblib"))
    import leadscore.api as api
    importlib.reload(api)
    return TestClient(api.app)


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


HOT = dict(source="referral", service="voice_over", city_tier="tier2", hour=19, weekday=2,
           first_response_min=2, msgs_in=9, msgs_out=12, sent_voice_note=True, asked_price=True,
           demo_viewed=True, followups=3)
COLD = dict(source="csv_import", service="ai_video", city_tier="tier3", hour=3, weekday=6,
            first_response_min=900, msgs_in=0, msgs_out=1, followups=0)


def test_health(client):
    assert client.get("/health").json() == {"ok": True}


def test_engaged_fast_lead_outscores_cold_import(client):
    hot = client.post("/score", json=HOT).json()
    cold = client.post("/score", json=COLD).json()
    assert hot["probability"] > cold["probability"]
    assert cold["band"] == "cold"
    assert len(hot["reasons"]) == 3


def test_invalid_input_is_rejected(client):
    assert client.post("/score", json={**HOT, "hour": 25}).status_code == 422
    assert client.post("/score", json={**HOT, "source": "spam"}).status_code == 422
