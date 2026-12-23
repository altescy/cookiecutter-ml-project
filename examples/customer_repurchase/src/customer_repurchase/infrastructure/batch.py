from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date

import duckdb

from ..domain.data import Observation
from ..domain.model import Prediction
from .dataset import Query, read_features, verify_snapshot


@dataclass
class WarehouseReader:
    as_of: date
    query: Query

    def read(self) -> Iterator[tuple[str, Observation]]:
        return read_features(self.query, self.as_of)


@dataclass
class WarehouseWriter:
    db: duckdb.DuckDBPyConnection
    as_of: date
    uri: str
    started: bool = False

    def write(self, key: str, prediction: Prediction) -> None:
        if not self.started:
            self.db.execute("""
                CREATE OR REPLACE TABLE predictions (
                    customer_id VARCHAR PRIMARY KEY, as_of DATE,
                    probability DOUBLE, model_uri VARCHAR
                )
            """)
            self.started = True
        self.db.execute(
            "INSERT INTO predictions VALUES (?, ?, ?, ?)", [key, self.as_of, prediction.probability, self.uri]
        )


@contextmanager
def open_batch(
    source: str, destination: str, query: Query, uri: str
) -> Iterator[tuple[WarehouseReader, WarehouseWriter]]:
    verify_snapshot()
    cutoff = date.fromisoformat(source)
    with duckdb.connect(destination) as db:
        db.begin()
        writer = WarehouseWriter(db, cutoff, uri)
        yield WarehouseReader(cutoff, query), writer
        if not writer.started:
            raise ValueError("No predictions to publish")
        db.commit()
