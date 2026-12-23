from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import pandas as pd
from pydantic import BaseModel
from sklearn.pipeline import Pipeline

from .data import Observation
from .features import Feature

MODEL_VERSION = "model-v1"


class Prediction(BaseModel):
    expected_rentals: float


@runtime_checkable
class Predictor(Protocol):
    def predict(self, observations: Sequence[Observation]) -> Sequence[Prediction]:
        """Return one prediction per observation, in order."""
        ...


def transform(features: Sequence[Feature], rows: Sequence[Observation]) -> pd.DataFrame:
    if not features:
        raise ValueError("Select at least one feature")
    return pd.DataFrame(
        {f"feature_{i}": [feature.extract(row) for row in rows] for i, feature in enumerate(features)},
        dtype=float,
    )


@dataclass
class SklearnPredictor:
    pipeline: Pipeline
    features: list[Feature]

    def predict(self, observations: Sequence[Observation]) -> list[Prediction]:
        frame = transform(self.features, observations)
        return [Prediction(expected_rentals=value) for value in self.pipeline.predict(frame)]


@dataclass
class Reference:
    """Use one historical statistic directly as the forecast."""

    feature: Feature

    def predict(self, observations: Sequence[Observation]) -> list[Prediction]:
        return [Prediction(expected_rentals=self.feature.extract(row)) for row in observations]
