from collections.abc import Iterator
from unittest.mock import Mock

import pytest

from {{ cookiecutter.__package_name }}.application.batch import run_batch
from {{ cookiecutter.__package_name }}.domain.data import Observation
from {{ cookiecutter.__package_name }}.domain.model import Prediction


def test_streams_results_with_the_original_keys() -> None:
    observations = [Observation.model_construct() for _ in range(3)]
    predictions = [Prediction.model_construct() for _ in observations]
    predictor = Mock()
    predictor.predict.side_effect = [predictions[:2], predictions[2:]]
    output: list[tuple[int, Prediction]] = []

    class Reader:
        def read(self) -> Iterator[tuple[int, Observation]]:
            yield 7, observations[0]
            yield 2, observations[1]
            assert len(output) == 2
            yield 7, observations[2]

    class Writer:
        def write(self, key: int, prediction: Prediction) -> None:
            output.append((key, prediction))

    run_batch(predictor, Reader(), Writer(), batch_size=2)
    assert [key for key, _ in output] == [7, 2, 7]
    assert all(actual is expected for (_, actual), expected in zip(output, predictions, strict=True))


def test_mismatched_batch_is_not_written() -> None:
    reader, writer, predictor = Mock(), Mock(), Mock()
    reader.read.return_value = [("id", Observation.model_construct())]
    predictor.predict.return_value = []
    with pytest.raises(ValueError, match="one prediction"):
        run_batch(predictor, reader, writer)
    writer.write.assert_not_called()
