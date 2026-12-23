from abc import ABC, abstractmethod
from dataclasses import dataclass
from statistics import mean, pstdev
from typing import ClassVar

from .data import Observation

FEATURE_VERSION = "features-v1"


@dataclass(frozen=True)
class Feature(ABC):
    """A named, configurable transformation of one observation."""

    kind: ClassVar[str]

    @abstractmethod
    def extract(self, observation: Observation) -> float: ...


class InsufficientHistory(ValueError):
    """The request lacks enough previous days for a selected feature."""


def recent(row: Observation, days: int) -> tuple[int, ...]:
    if days < 1:
        raise ValueError("The configured window must be positive")
    if days > len(row.history):
        raise InsufficientHistory(f"Expected at least {days} complete days of history")
    return row.history[-days:]


@dataclass(frozen=True)
class Lag(Feature):
    kind = "lag"
    days: int

    def extract(self, observation: Observation) -> float:
        return recent(observation, self.days)[0]


@dataclass(frozen=True)
class RollingMean(Feature):
    kind = "rolling_mean"
    window: int

    def extract(self, observation: Observation) -> float:
        return mean(recent(observation, self.window))


@dataclass(frozen=True)
class RollingStd(Feature):
    kind = "rolling_std"
    window: int

    def extract(self, observation: Observation) -> float:
        return pstdev(recent(observation, self.window))


@dataclass(frozen=True)
class DayOfWeek(Feature):
    kind = "day_of_week"

    def extract(self, observation: Observation) -> float:
        return observation.date.weekday()


FEATURE_TYPES = {cls.kind: cls for cls in (Lag, RollingMean, RollingStd, DayOfWeek)}
