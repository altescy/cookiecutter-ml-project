import csv
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from ..domain.data import Observation
from ..domain.model import Prediction

# Map observation fields to their CSV column names.
INPUT_COLUMNS = {name: name for name in Observation.model_fields}


def parse_observation(row: dict[str, str]) -> Observation:
    if None in row or None in row.values():
        raise ValueError("CSV row length does not match the header")
    values = {name: row[column] for name, column in INPUT_COLUMNS.items() if column in row}
    return Observation.model_validate({**values, "history": json.loads(values["history"])})


@dataclass
class CsvBatchReader:
    rows: csv.DictReader[str]

    def read(self) -> Iterator[tuple[dict[str, str], Observation]]:
        for row in self.rows:
            yield row, parse_observation(row)


@dataclass
class CsvBatchWriter:
    rows: csv.DictWriter[str]
    uri: str

    def write(self, key: dict[str, str], prediction: Prediction) -> None:
        self.rows.writerow({**key, **prediction.model_dump(mode="json"), "model_uri": self.uri})


@contextmanager
def open_batch(source: str, destination: str, uri: str) -> Iterator[tuple[CsvBatchReader, CsvBatchWriter]]:
    src, dst = Path(source), Path(destination)
    if src.resolve() == dst.resolve():
        raise ValueError("Input and output paths must differ")
    with src.open(newline="", encoding="utf-8") as inputs, TemporaryDirectory(dir=dst.parent) as directory:
        reader = csv.DictReader(inputs, strict=True)
        columns = reader.fieldnames or []
        required = {INPUT_COLUMNS[name] for name, field in Observation.model_fields.items() if field.is_required()}
        if not required.issubset(columns) or set(columns).isdisjoint(INPUT_COLUMNS.values()):
            raise ValueError("CSV header must include the required observation fields")
        fields = [*columns, *Prediction.model_fields, "model_uri"]
        if len(set(fields)) != len(fields):
            raise ValueError("CSV columns and output fields must have unique names")

        temporary = Path(directory) / "output.csv"
        with temporary.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()

            yield CsvBatchReader(reader), CsvBatchWriter(writer, uri)
        temporary.replace(dst)
