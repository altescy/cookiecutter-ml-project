from collections.abc import Iterable

from ..domain.data import Sample
from ..domain.model import Predictor


def evaluate(model: Predictor, samples: Iterable[Sample]) -> dict[str, float]:
    """Pair targets with observations, stream through predict_records and aggregate metrics."""
    raise NotImplementedError
