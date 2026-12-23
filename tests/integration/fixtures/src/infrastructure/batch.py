import csv
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from ..domain.data import Observation
from ..domain.model import Prediction


@dataclass
class Reader:
    rows: csv.DictReader[str]

    def read(self) -> Iterator[tuple[str, Observation]]:
        for row in self.rows:
            yield row["request_id"], Observation(x=int(row["x"]))


@dataclass
class Writer:
    rows: csv.DictWriter[str]

    def write(self, key: str, prediction: Prediction) -> None:
        self.rows.writerow({"request_id": key, "estimate": prediction.estimate})


@contextmanager
def open_batch(source: str, destination: str) -> Iterator[tuple[Reader, Writer]]:
    with Path(source).open(newline="") as inputs, Path(destination).open("w", newline="") as outputs:
        writer = csv.DictWriter(outputs, fieldnames=["request_id", "estimate"])
        writer.writeheader()
        yield Reader(csv.DictReader(inputs)), Writer(writer)
