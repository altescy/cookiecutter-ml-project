from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from {{ cookiecutter.__package_name }}.bootstrap import factory
from {{ cookiecutter.__package_name }}.interface.web.app import create_app


def test_model_lifespan(monkeypatch: pytest.MonkeyPatch) -> None:
    loader = Mock()
    monkeypatch.setenv("MODEL_URI", "models:/test/1")
    monkeypatch.setattr(factory, "load_predictor", loader)
    batch_io = Mock()
    monkeypatch.setattr("{{ cookiecutter.__package_name }}.infrastructure.batch.open_batch", batch_io)
    app = create_app()
    assert "/predict" in app.openapi()["paths"]
    loader.assert_not_called()
    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 200
        assert app.state.container.predictor is loader.return_value
        assert client.post("/predict/batch", json=[]).status_code == 422
        assert client.post("/predict/batch", json=[{}] * 129).status_code == 422
    loader.assert_called_once_with("models:/test/1")
    batch_io.assert_not_called()
    assert not hasattr(app.state, "container")


def test_failed_model_load_prevents_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_URI", "models:/test/1")
    monkeypatch.setattr(factory, "load_predictor", Mock(side_effect=RuntimeError("load failed")))
    with pytest.raises(RuntimeError, match="load failed"), TestClient(create_app()):
        pytest.fail("Startup should have failed")
