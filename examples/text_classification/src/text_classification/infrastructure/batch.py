import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

from pydantic import BaseModel, ConfigDict, Field

from ..domain.data import Observation
from ..domain.model import Prediction


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=1)
    text: str


def parse_record(line: str) -> tuple[str, Observation]:
    review = Review.model_validate_json(line)
    return review.request_id, Observation(text=review.text)


@dataclass
class JsonLinesBatchReader:
    file: TextIO

    def read(self) -> Iterator[tuple[str, Observation]]:
        for line in self.file:
            yield parse_record(line)


@dataclass
class JsonLinesBatchWriter:
    file: TextIO
    uri: str

    def write(self, key: str, prediction: Prediction) -> None:
        row = {"request_id": key, **prediction.model_dump(mode="json"), "model_uri": self.uri}
        self.file.write(json.dumps(row, allow_nan=False) + "\n")


@contextmanager
def open_batch(source: str, destination: str, uri: str) -> Iterator[tuple[JsonLinesBatchReader, JsonLinesBatchWriter]]:
    src, dst = Path(source), Path(destination)
    if src.resolve() == dst.resolve():
        raise ValueError("Input and output paths must differ")
    with src.open(encoding="utf-8") as inputs, TemporaryDirectory(dir=dst.parent) as directory:
        temporary = Path(directory) / "output.jsonl"
        with temporary.open("w", encoding="utf-8") as file:
            yield JsonLinesBatchReader(inputs), JsonLinesBatchWriter(file, uri)
        temporary.replace(dst)
