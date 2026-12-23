"""Keep the record key alongside each prediction and out of the model."""

from collections.abc import Iterable
from typing import Protocol

from .data import Observation
from .model import Prediction


class BatchReader[Key](Protocol):
    def read(self) -> Iterable[tuple[Key, Observation]]:
        """Read keyed observations in input order."""
        ...


class BatchWriter[Key](Protocol):
    def write(self, key: Key, prediction: Prediction) -> None:
        """Write one prediction with the key supplied by the reader."""
        ...
