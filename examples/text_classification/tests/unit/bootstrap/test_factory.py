from unittest.mock import Mock

import pytest

from text_classification.bootstrap import factory
from text_classification.bootstrap.settings import AppSettings


def test_predictor_is_scoped_to_one_container(monkeypatch: pytest.MonkeyPatch) -> None:
    predictor, replacement = Mock(), Mock()
    loader = Mock(side_effect=[predictor, replacement])
    monkeypatch.setattr(factory, "load_predictor", loader)
    resolve = Mock(side_effect=["models:/test/1", "models:/test/2"])
    monkeypatch.setattr(factory, "resolve_uri", resolve)
    monkeypatch.setenv("MODEL_URI", "models:/test@champion")
    first = factory.build_container(AppSettings())
    assert first.predictor is predictor
    assert first.model_uri == "models:/test/1"
    resolve.assert_called_once_with("models:/test@champion")
    loader.assert_called_once_with("models:/test/1")

    second = factory.build_container(AppSettings())
    assert second.predictor is replacement
    assert first.predictor is predictor
    loader.assert_called_with("models:/test/2")
    assert first.model_uri == "models:/test/1"
    assert second.model_uri == "models:/test/2"
    assert resolve.call_count == 2
