from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date as Date
from datetime import timedelta

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt


class Observation(BaseModel):
    """The forecast date and consecutive daily counts ending the day before."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    date: Date
    history: tuple[NonNegativeInt, ...] = Field(min_length=1)


Target = float


@dataclass(frozen=True)
class Sample:
    row_id: str
    observation: Observation
    target: Target


@dataclass(frozen=True)
class Dataset:
    train: Sequence[Sample]
    validation: Sequence[Sample]
    test: Sequence[Sample]
    split_params: dict[str, int | str]


def split(
    rows: Sequence[tuple[Date, int]],
    lookback: int,
    train_start: str,
    validation_start: str,
    test_start: str,
    test_end: str,
) -> Dataset:
    start, validation, test, end = map(Date.fromisoformat, (train_start, validation_start, test_start, test_end))
    if not start < validation < test < end or lookback < 1:
        raise ValueError("Expected ordered date boundaries and a positive lookback")
    params: dict[str, int | str] = {
        "lookback": lookback,
        "train_start": train_start,
        "validation_start": validation_start,
        "test_start": test_start,
        "test_end": test_end,
    }
    train: list[Sample] = []
    validation_rows: list[Sample] = []
    test_rows: list[Sample] = []
    data = Dataset(train, validation_rows, test_rows, params)
    history: deque[int] = deque(maxlen=lookback)
    previous = None
    for day, count in rows:
        if previous is not None and day != previous + timedelta(days=1):
            raise ValueError(f"Nonconsecutive date: {day}")
        if start <= day < end and len(history) >= lookback:
            part = train if day < validation else validation_rows if day < test else test_rows
            observation = Observation(date=day, history=tuple(history))
            part.append(Sample(day.isoformat(), observation, count))
        # Today's demand is available only for subsequent forecasts.
        history.append(count)
        previous = day
    if not all((data.train, data.validation, data.test)):
        raise ValueError("Each chronological split needs at least one example")
    return data
