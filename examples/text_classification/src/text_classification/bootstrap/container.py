from dataclasses import dataclass

from ..domain.batch import BatchReader, BatchWriter
from ..domain.model import Predictor


@dataclass(frozen=True)
class Container:
    predictor: Predictor
    model_uri: str


@dataclass(frozen=True)
class BatchContainer[Key](Container):
    reader: BatchReader[Key]
    writer: BatchWriter[Key]
