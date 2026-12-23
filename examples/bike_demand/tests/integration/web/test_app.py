from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from bike_demand.bootstrap import factory
from bike_demand.interface.web.app import create_app
from bike_demand.interface.web.dependencies import get_predictor


def test_model_lifespan(monkeypatch: pytest.MonkeyPatch) -> None:
    loader = Mock()
    monkeypatch.setenv("MODEL_URI", "models:/test/1")
    monkeypatch.setattr(factory, "load_predictor", loader)
    batch_io = Mock()
    monkeypatch.setattr("bike_demand.infrastructure.batch.open_batch", batch_io)
    app = create_app()
    assert "/predict" in app.openapi()["paths"]
    loader.assert_not_called()
    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 200
        assert app.state.container.predictor is loader.return_value
        assert client.post("/predict/batch", json=[]).status_code == 422
        assert client.post("/predict/batch", json=[{}] * 129).status_code == 422
        assert client.post("/predict", json={}).status_code == 422
    loader.assert_called_once_with("models:/test/1")
    batch_io.assert_not_called()
    assert not hasattr(app.state, "container")


def test_failed_model_load_prevents_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_URI", "models:/test/1")
    monkeypatch.setattr(factory, "load_predictor", Mock(side_effect=RuntimeError("load failed")))
    with pytest.raises(RuntimeError, match="load failed"), TestClient(create_app()):
        pytest.fail("Startup should have failed")


def test_model_override_and_private_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_URI", "models:/test/1")
    loader = Mock()
    monkeypatch.setattr(factory, "load_predictor", loader)
    app = create_app()
    override = Mock()
    app.dependency_overrides[get_predictor] = lambda: override
    body = {"date": "2012-12-29", "history": [1, 2]}
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.post("/predict", json={**body, "history": "[1, 2]"}).status_code == 422
        override.predict.return_value = []
        assert client.post("/predict", json=body).status_code == 500
        override.predict.side_effect = ValueError("model failure")
        response = client.post("/predict", json=body)
        assert response.status_code == 500
        assert "model failure" not in response.text
        assert override.predict.call_count == 2
        loader.return_value.predict.assert_not_called()
