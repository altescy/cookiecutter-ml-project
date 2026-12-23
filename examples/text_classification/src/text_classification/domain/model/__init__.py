from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from pydantic import BaseModel

from ..data import Observation, Target


class Prediction(BaseModel):
    sentiment: Target
    probabilities: dict[Target, float]


@runtime_checkable
class Predictor(Protocol):
    def predict(self, observations: Sequence[Observation]) -> Sequence[Prediction]:
        """Return one prediction per observation, in order."""
        ...
