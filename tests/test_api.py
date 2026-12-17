import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.explain import contributions
from src.features import build_features
import pandas as pd

DRAIN = dict(step=3, type="TRANSFER", amount=450000.0, oldbalanceOrg=450000.0, newbalanceOrig=0.0,
             oldbalanceDest=0.0, newbalanceDest=0.0)
NORMAL = dict(step=14, type="TRANSFER", amount=25000.0, oldbalanceOrg=180000.0, newbalanceOrig=155000.0,
              oldbalanceDest=60000.0, newbalanceDest=85000.0)


@pytest.fixture()
def client(trained_dir, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(trained_dir))
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["threshold"] is not None


def test_drained_account_scores_higher_than_normal(client):
    bad = client.post("/predict", json=DRAIN).json()
    ok = client.post("/predict", json=NORMAL).json()
    assert bad["fraud_probability"] > ok["fraud_probability"]
    assert bad["decision"] == "flag" and ok["decision"] == "approve"
    assert len(bad["top_reasons"]) == 3


def test_out_of_scope_type_is_approved(client):
    r = client.post("/predict", json={**NORMAL, "type": "PAYMENT"}).json()
    assert r["decision"] == "approve" and r["in_scope"] is False and r["fraud_probability"] is None


def test_validation_rejects_bad_input(client):
    assert client.post("/predict", json={**NORMAL, "type": "BITCOIN"}).status_code == 422
    assert client.post("/predict", json={**NORMAL, "amount": -5}).status_code == 422
    assert client.post("/predict", json={"amount": 5}).status_code == 422


def test_shap_values_add_up_to_the_model_output(trained_dir, metadata):
    import joblib
    model = joblib.load(trained_dir / "model.joblib")
    X = build_features(pd.DataFrame([DRAIN, NORMAL]))
    c = contributions(model, X, metadata["best_iteration"])
    margin = c.sum(axis=1)                                  # SHAP values + bias = log-odds
    proba = model.predict_proba(X)[:, 1]
    np.testing.assert_allclose(1 / (1 + np.exp(-margin)), proba, atol=1e-4)
