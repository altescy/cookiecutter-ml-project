from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field
from sklearn.pipeline import Pipeline

from .data import Observation
from .features import matrix


class Prediction(BaseModel):
    probability: float = Field(ge=0, le=1)


@runtime_checkable
class Predictor(Protocol):
    def predict(self, observations: Sequence[Observation]) -> Sequence[Prediction]: ...


@dataclass
class PurchasePredictor:
    columns: tuple[str, ...]
    pipeline: Pipeline

    def predict(self, observations: Sequence[Observation]) -> list[Prediction]:
        probabilities = self.pipeline.predict_proba(matrix(observations, self.columns))
        return [Prediction(probability=value) for value in probabilities[:, 1]]
