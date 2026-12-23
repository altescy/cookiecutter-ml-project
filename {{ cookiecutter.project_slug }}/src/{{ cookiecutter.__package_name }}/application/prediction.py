"""Run inference in bounded batches, preserving each record's context."""

from collections.abc import Iterable, Iterator
from itertools import batched

from ..domain.data import Observation
from ..domain.model import Prediction, Predictor


def predict_records[Context](
    model: Predictor, records: Iterable[tuple[Context, Observation]], batch_size: int = 128
) -> Iterator[tuple[Context, Prediction]]:
    """Pass a key, raw record or evaluation target through without exposing it to the model."""
    for batch in batched(records, batch_size):
        predictions = model.predict([observation for _, observation in batch])
        if len(predictions) != len(batch):
            raise ValueError("Expected one prediction per observation")
        for (context, _), prediction in zip(batch, predictions, strict=True):
            yield context, prediction


def predict_batches(
    model: Predictor, observations: Iterable[Observation], batch_size: int = 128
) -> Iterator[Prediction]:
    records = ((None, observation) for observation in observations)
    for _, prediction in predict_records(model, records, batch_size):
        yield prediction
