from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from pydantic import BaseModel

from .data import Observation


class Prediction(BaseModel):
    estimate: int


@runtime_checkable
class Predictor(Protocol):
    def predict(self, observations: Sequence[Observation]) -> Sequence[Prediction]:
        """Return one prediction per observation, in order."""
        ...


@dataclass
class Offset:
    value: int

    def predict(self, observations: Sequence[Observation]) -> list[Prediction]:
        return [Prediction(estimate=row.x + self.value) for row in observations]
