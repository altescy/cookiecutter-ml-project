from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb

from ..domain.data import Observation, Sample, label_end, label_samples, validate_split

if TYPE_CHECKING:
    from .model import ModelSpec

SOURCE = Path(__file__).parents[1] / "orders.parquet"
SNAPSHOT = "648db9316fc7d6d349002ebefe9e92cdf72e2fbf829975bf339a2d07e5caf0ad"
START = date(2010, 12, 1)
END = date(2011, 12, 9)  # Exclude the final, partial day.


@dataclass(frozen=True)
class Query:
    sql: str
    window_days: int

    def __post_init__(self) -> None:
        if not 1 <= self.window_days <= 90:
            raise ValueError("The feature window must be between 1 and 90 days")


@dataclass
class Extract:
    query: Query
    rows: dict[str, dict[str, Observation]]


@dataclass
class Labels:
    sql: str
    horizon_days: int
    positives: dict[str, set[str]]


def read_features(query: Query, as_of: date) -> Iterator[tuple[str, Observation]]:
    if not START + timedelta(days=90) <= as_of <= END:
        raise ValueError("The 90-day cohort needs complete history")
    with duckdb.connect() as db:
        db.read_parquet(str(SOURCE)).filter(f"ordered_on < DATE '{as_of.isoformat()}'").create_view("orders")
        result = db.execute(query.sql, {"as_of": as_of, "since": as_of - timedelta(days=query.window_days)})
        key, *columns = [column[0] for column in result.description]
        if key != "customer_id" or not columns or len(set(columns)) != len(columns) or key in columns:
            raise ValueError("Expected customer_id followed by unique feature columns")
        previous = None
        while rows := result.fetchmany(512):
            for customer, *values in rows:
                if not isinstance(customer, int) or (previous is not None and customer <= previous):
                    raise ValueError("Expected one row per customer in ascending ID order")
                previous = customer
                yield str(customer), Observation(features=dict(zip(columns, values, strict=True)))


def extract(sql: str, window_days: int, dates: list[str]) -> Extract:
    verify_snapshot()
    query = Query(sql, window_days)
    return Extract(query, {day: dict(read_features(query, date.fromisoformat(day))) for day in dates})


def labels(sql: str, dates: list[str], horizon_days: int) -> Labels:
    verify_snapshot()
    result: dict[str, set[str]] = {}
    with duckdb.connect() as db:
        db.read_parquet(str(SOURCE)).create_view("orders")
        for day in dates:
            cutoff = date.fromisoformat(day)
            end = label_end(cutoff, horizon_days)
            if end > END:
                raise ValueError("Incomplete label window")
            result[day] = {str(row[0]) for row in db.execute(sql, {"as_of": cutoff, "end": end}).fetchall()}
    return Labels(sql, horizon_days, result)


def verify_snapshot() -> None:
    with duckdb.connect() as db:
        if db.execute("SELECT sha256(content) FROM read_blob(?)", [str(SOURCE)]).fetchone() != (SNAPSHOT,):
            raise ValueError("Unexpected order snapshot")


def restore_test(spec: "ModelSpec", as_of: str) -> Iterator[Sample]:
    """Replay the saved input and target definitions on a later date."""
    if spec.snapshot != SNAPSHOT:
        raise ValueError("Use the training snapshot to replay evaluation")
    cutoff = date.fromisoformat(as_of)
    validate_split(max(map(date.fromisoformat, spec.dates)), cutoff, spec.horizon_days)
    positives = labels(spec.label_sql, [as_of], spec.horizon_days).positives[as_of]
    yield from label_samples(read_features(spec.query, cutoff), positives)
