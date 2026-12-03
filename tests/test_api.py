"""API smoke tests: every endpoint answers, and bad input gets a clear message."""
import pytest

from src.config import MODELS_DIR

pytestmark = pytest.mark.skipif(not (MODELS_DIR / "win_prob_inn2.json").exists(), reason="models not trained")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from src.api.server import app
    return TestClient(app)


def test_meta_and_frontend(client):
    assert client.get("/").status_code == 200
    m = client.get("/api/meta").json()
    assert m["venues"] and m["seasons"]


def test_live_chase(client):
    r = client.get("/api/live", params=dict(innings=2, runs=120, wickets=4, overs=14.0, target=190)).json()
    assert 0 <= r["win_pct"] <= 100
    assert r["runs_needed"] == 70 and r["balls_left"] == 36
    assert len(r["next_ball"]) == 5 and r["plan"]["grid"]


def test_live_rejects_bad_overs_and_missing_target(client):
    assert client.get("/api/live", params=dict(innings=2, runs=10, wickets=0, overs=1.7, target=100)).status_code == 400
    assert client.get("/api/live", params=dict(innings=2, runs=10, wickets=0, overs=1.2)).status_code == 400


def test_match_batter_venue_model(client):
    mid = client.get("/api/meta").json()["latest_match"]
    m = client.get(f"/api/match/{mid}").json()
    assert m["points"] and m["turning"]
    b = client.get("/api/batter/V Kohli").json()
    assert b["plan"] and b["total"]["balls"] > 100
    assert client.get("/api/batter/Nobody Atall").status_code == 404
    v = client.get("/api/venue", params={"venue": "Eden Gardens"}).json()
    assert v["table"][0]["defend_win_pct"] < v["table"][-1]["defend_win_pct"]
    assert client.get("/api/model").json()["calibration"]
