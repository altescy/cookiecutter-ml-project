import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Target = Literal["negative", "positive"]
LABELS: tuple[Target, ...] = ("negative", "positive")


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    text: str = Field(min_length=1, max_length=2000)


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
    split_params: dict[str, int]


def split(rows: Sequence[Sample], seed: int, holdout_per_class: int, test_seed: int = 42) -> Dataset:
    if len({row.row_id for row in rows}) != len(rows):
        raise ValueError("Duplicate review identity")
    test_rng = random.Random(test_seed)
    development_rng = random.Random(seed)
    train: list[Sample] = []
    validation_rows: list[Sample] = []
    test_rows: list[Sample] = []
    data = Dataset(
        train,
        validation_rows,
        test_rows,
        {"seed": seed, "test_seed": test_seed, "holdout_per_class": holdout_per_class},
    )
    n = holdout_per_class
    for label in sorted(LABELS):
        group = [row for row in rows if row.target == label]
        if n < 1 or 2 * n >= len(group):
            raise ValueError("Every split needs examples of each class")
        # Keep the original test slice for the reference split.
        fixed = group.copy()
        test_rng.shuffle(fixed)
        test = fixed[n : 2 * n]
        test_rows.extend(test)
        reserved = {row.row_id for row in test}
        development_rng.shuffle(group)
        development = [row for row in group if row.row_id not in reserved]
        validation_rows.extend(development[:n])
        train.extend(development[n:])
    return data
