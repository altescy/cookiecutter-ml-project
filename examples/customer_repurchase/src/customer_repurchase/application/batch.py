from ..domain.batch import BatchReader, BatchWriter
from ..domain.model import Predictor
from .prediction import predict_records


def run_batch[Key](
    predictor: Predictor, reader: BatchReader[Key], writer: BatchWriter[Key], batch_size: int = 128
) -> None:
    for key, prediction in predict_records(predictor, reader.read(), batch_size):
        writer.write(key, prediction)
