from unittest.mock import Mock

import pytest

from {{ cookiecutter.__package_name }}.application.prediction import predict_batches
from {{ cookiecutter.__package_name }}.domain.data import Observation
from {{ cookiecutter.__package_name }}.domain.model import Prediction


def test_streaming_predictions() -> None:
    observations = [Observation.model_construct() for _ in range(3)]
    expected = [Prediction.model_construct() for _ in observations]
    model = Mock()
    model.predict.side_effect = [expected[:2], expected[2:]]
    results = predict_batches(model, iter(observations), batch_size=2)
    assert next(results) is expected[0]
    model.predict.assert_called_once_with(observations[:2])
    assert next(results) is expected[1]
    assert next(results) is expected[2]
    assert list(results) == []


def test_rejects_incomplete_batch() -> None:
    model = Mock()
    model.predict.return_value = []
    with pytest.raises(ValueError, match="one prediction"):
        list(predict_batches(model, [Observation.model_construct()]))
