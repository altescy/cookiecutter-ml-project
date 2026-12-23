from unittest.mock import Mock

import pytest

from {{ cookiecutter.__package_name }}.bootstrap import factory
from {{ cookiecutter.__package_name }}.bootstrap.settings import AppSettings


def test_predictor_is_scoped_to_one_container(monkeypatch: pytest.MonkeyPatch) -> None:
    predictor, replacement = Mock(), Mock()
    loader = Mock(side_effect=[predictor, replacement])
    monkeypatch.setattr(factory, "load_predictor", loader)
    monkeypatch.setenv("MODEL_URI", "models:/test/1")
    first = factory.build_container(AppSettings())
    assert first.predictor is predictor
    monkeypatch.setenv("MODEL_URI", "models:/test/2")
    loader.assert_called_once_with("models:/test/1")

    second = factory.build_container(AppSettings())
    assert second.predictor is replacement
    assert first.predictor is predictor
    loader.assert_called_with("models:/test/2")
