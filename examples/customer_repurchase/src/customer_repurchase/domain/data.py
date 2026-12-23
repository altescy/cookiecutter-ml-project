from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import date, timedelta

from pydantic import BaseModel, ConfigDict, FiniteFloat


class Observation(BaseModel):
    """One aggregate row. Customer identity stays outside the feature vector."""

    model_config = ConfigDict(extra="forbid")
    features: dict[str, FiniteFloat]


@dataclass(frozen=True)
class Sample:
    observation: Observation
    target: bool


@dataclass
class Dataset:
    train: Sequence[Sample]
    validation: Sequence[Sample]


def label_samples(rows: Iterable[tuple[str, Observation]], positives: set[str]) -> Iterator[Sample]:
    for key, observation in rows:
        yield Sample(observation, key in positives)


def label_end(as_of: date, horizon_days: int) -> date:
    """The label interval includes as_of and excludes this boundary."""
    if horizon_days < 1:
        raise ValueError("Expected a positive label horizon")
    return as_of + timedelta(days=horizon_days)


def validate_split(previous: date, following: date, horizon_days: int) -> None:
    if label_end(previous, horizon_days) > following:
        raise ValueError("Label windows overlap")


def split(rows: dict[str, dict[str, Observation]], positives: dict[str, set[str]], horizon_days: int) -> Dataset:
    if rows.keys() != positives.keys():
        raise ValueError("Feature and label dates differ")
    if len(rows) != 2:
        raise ValueError("Provide one training date and one validation date")
    train, validation = sorted(rows, key=date.fromisoformat)
    validate_split(date.fromisoformat(train), date.fromisoformat(validation), horizon_days)
    return Dataset(
        list(label_samples(rows[train].items(), positives[train])),
        list(label_samples(rows[validation].items(), positives[validation])),
    )
