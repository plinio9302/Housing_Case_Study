import json
from pathlib import Path

import pytest

from api.app import ARTIFACT_DIR, create_app


@pytest.fixture(scope="module")
def meta():
    return json.loads((ARTIFACT_DIR / "model_meta.json").read_text())


@pytest.fixture(scope="module")
def client():
    return create_app().test_client()


@pytest.fixture
def morty(meta):
    return dict(meta["morty"]["inputs"])


def test_health(client):
    body = client.get("/api/health").get_json()
    assert body["status"] == "ok"


def test_schema_lists_every_feature(client, meta):
    body = client.get("/api/schema").get_json()
    assert [f["name"] for f in body["features"]] == [f["name"] for f in meta["features"]]
    assert body["example"]["inputs"]["Neighborhood"] == "Mitchel"


def test_predict_matches_training_run(client, morty, meta):
    """The served model is refit on all rows, so allow a small difference from
    the train only prediction stored at training time."""
    res = client.post("/api/predict", json=morty)
    assert res.status_code == 200
    body = res.get_json()
    assert body["predicted_price"] == pytest.approx(meta["morty"]["predicted"], rel=0.03)
    assert body["interval"]["low"] < body["predicted_price"] < body["interval"]["high"]


def test_bigger_better_house_costs_more(client, morty):
    base = client.post("/api/predict", json=morty).get_json()["predicted_price"]
    upgraded = {**morty, "GrLivArea": morty["GrLivArea"] + 500, "OverallQual": 8, "KitchenQual": "Ex"}
    assert client.post("/api/predict", json=upgraded).get_json()["predicted_price"] > base


def test_missing_field(client, morty):
    del morty["GrLivArea"]
    res = client.post("/api/predict", json=morty)
    assert res.status_code == 400
    assert res.get_json()["fields"] == {"GrLivArea": "Required."}


@pytest.mark.parametrize("field,value", [
    ("GrLivArea", "big"),        # wrong type
    ("GrLivArea", 99999),        # outside the training range
    ("GrLivArea", -5),
    ("OverallQual", 7.5),        # must be whole
    ("OverallQual", True),       # bool is not a number here
    ("Neighborhood", "Narnia"),  # unseen category
    ("KitchenQual", "Po"),
])
def test_bad_values_are_rejected(client, morty, field, value):
    res = client.post("/api/predict", json={**morty, field: value})
    assert res.status_code == 400
    assert field in res.get_json()["fields"]


def test_remodel_before_built(client, morty):
    res = client.post("/api/predict", json={**morty, "YearBuilt": 2000, "YearRemodAdd": 1990})
    assert res.status_code == 400
    assert "YearRemodAdd" in res.get_json()["fields"]


def test_unknown_field_and_bad_body(client, morty):
    assert client.post("/api/predict", json={**morty, "Pool": 1}).status_code == 400
    assert client.post("/api/predict", data="not json", content_type="application/json").status_code == 400
    assert client.post("/api/predict", json=[1, 2]).status_code == 400


def test_errors_are_json(client):
    assert client.get("/api/nope").get_json() == {"error": "Not found."}
    assert client.get("/api/predict").status_code == 405


def test_missing_model_gives_clear_error(tmp_path: Path):
    with pytest.raises(RuntimeError, match="python -m ml.train"):
        create_app(tmp_path)
