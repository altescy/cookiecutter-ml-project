from unittest.mock import Mock

import pytest

from customer_repurchase.bootstrap import factory
from customer_repurchase.bootstrap.settings import AppSettings


def test_predictor_is_scoped_to_one_container(monkeypatch: pytest.MonkeyPatch) -> None:
    predictor, replacement = Mock(), Mock()
    loader = Mock(side_effect=[(predictor, Mock()), (replacement, Mock())])
    monkeypatch.setattr(factory, "load", loader)
    monkeypatch.setenv("MODEL_URI", "models:/test/1")
    first = factory.build_container(AppSettings())
    assert first.predictor is predictor
    monkeypatch.setenv("MODEL_URI", "models:/test/2")
    loader.assert_called_once_with("models:/test/1")

    second = factory.build_container(AppSettings())
    assert second.predictor is replacement
    assert first.predictor is predictor
    loader.assert_called_with("models:/test/2")
