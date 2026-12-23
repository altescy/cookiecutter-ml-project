from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from pydantic import BaseModel

from .data import Observation


class Prediction(BaseModel):
    """Define the output fields for a single observation."""


@runtime_checkable
class Predictor(Protocol):
    def predict(self, observations: Sequence[Observation]) -> Sequence[Prediction]:
        """Return one prediction per observation, in order."""
        ...
