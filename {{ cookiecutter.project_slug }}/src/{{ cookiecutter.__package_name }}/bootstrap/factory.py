from collections.abc import Iterator
from contextlib import contextmanager

from ..infrastructure.model import load_predictor
from .container import BatchContainer, Container
from .settings import AppSettings


def build_container(settings: AppSettings) -> Container:
    return Container(predictor=load_predictor(settings.model_uri))


@contextmanager
def build_batch_container(settings: AppSettings, source: str, destination: str) -> Iterator[BatchContainer[str]]:
    from ..infrastructure.batch import open_batch

    container = build_container(settings)
    with open_batch(source, destination) as (reader, writer):
        yield BatchContainer(predictor=container.predictor, reader=reader, writer=writer)
