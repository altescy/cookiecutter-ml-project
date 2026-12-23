from collections.abc import Iterable

from ..domain.data import Sample
from ..domain.metrics import score
from ..domain.model import Predictor
from .prediction import predict_records


def evaluate(model: Predictor, samples: Iterable[Sample]) -> dict[str, float]:
    records = ((sample.target, sample.observation) for sample in samples)
    return score(predict_records(model, records))
