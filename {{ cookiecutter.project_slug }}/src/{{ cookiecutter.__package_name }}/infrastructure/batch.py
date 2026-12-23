from contextlib import AbstractContextManager

from ..domain.batch import BatchReader, BatchWriter


def open_batch(source: str, destination: str) -> AbstractContextManager[tuple[BatchReader[str], BatchWriter[str]]]:
    """Open the reader and writer and publish output only on successful exit."""
    raise NotImplementedError
