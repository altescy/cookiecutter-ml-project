from collections.abc import Iterator
from contextlib import contextmanager

from ..infrastructure.model import load_predictor, resolve_uri
from .container import BatchContainer, Container
from .settings import AppSettings


def build_container(settings: AppSettings) -> Container:
    uri = resolve_uri(settings.model_uri)
    return Container(predictor=load_predictor(uri), model_uri=uri)


@contextmanager
def build_batch_container(
    settings: AppSettings, source: str, destination: str
) -> Iterator[BatchContainer[dict[str, str]]]:
    from ..infrastructure.batch import open_batch

    container = build_container(settings)
    with open_batch(source, destination, container.model_uri) as (reader, writer):
        yield BatchContainer(predictor=container.predictor, model_uri=container.model_uri, reader=reader, writer=writer)
