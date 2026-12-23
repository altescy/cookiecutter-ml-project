from collections.abc import Iterator
from contextlib import contextmanager

from ..infrastructure.model import load, resolve_uri
from .container import BatchContainer, Container
from .settings import AppSettings


def build_container(settings: AppSettings) -> Container:
    predictor, _ = load(resolve_uri(settings.model_uri))
    return Container(predictor=predictor)


@contextmanager
def build_batch_container(settings: AppSettings, source: str, destination: str) -> Iterator[BatchContainer[str]]:
    from ..infrastructure.batch import open_batch

    uri = resolve_uri(settings.model_uri)
    predictor, spec = load(uri)
    with open_batch(source, destination, spec.query, uri) as (reader, writer):
        yield BatchContainer(predictor=predictor, reader=reader, writer=writer)
