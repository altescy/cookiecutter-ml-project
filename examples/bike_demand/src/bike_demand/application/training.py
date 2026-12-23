from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..domain.data import Sample, Target
from ..domain.features import Feature
from ..domain.model import SklearnPredictor, transform


@runtime_checkable
class Estimator(Protocol):
    def fit(self, x: np.ndarray, y: list[float], /) -> object: ...


@dataclass
class Prepared:
    scaler: StandardScaler
    frame: pd.DataFrame
    targets: list[Target]
    features: list[Feature]


def prepare(samples: Sequence[Sample], features: list[Feature]) -> Prepared:
    raw = transform(features, [row.observation for row in samples])
    scaler = StandardScaler()
    frame = pd.DataFrame(scaler.fit_transform(raw))
    return Prepared(scaler, frame, [row.target for row in samples], features)


def fit(prepared: Prepared, estimator: Estimator) -> SklearnPredictor:
    estimator.fit(prepared.frame.to_numpy(), prepared.targets)
    pipeline = Pipeline([("scale", prepared.scaler), ("estimator", estimator)])
    return SklearnPredictor(pipeline, prepared.features)
