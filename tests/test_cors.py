import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(trained_dir, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(trained_dir))
    from api.main import app
    with TestClient(app) as c:
        yield c


def preflight(client, origin):
    return client.options("/predict", headers={
        "Origin": origin,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    })


def test_local_frontend_is_allowed(client):
    r = preflight(client, "http://localhost:5173")
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_unknown_origin_is_not_allowed(client):
    r = preflight(client, "https://evil.example")
    assert "access-control-allow-origin" not in r.headers
