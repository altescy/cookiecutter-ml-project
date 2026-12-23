from collections.abc import Iterable

from ..domain.data import Observation, Sample, Target
from ..domain.metrics import score
from ..domain.model import Predictor
from .prediction import predict_records


def evaluate(model: Predictor, samples: Iterable[Sample], *, min_words: int = 1) -> dict[str, float]:
    if min_words > 1:
        samples = (row for row in samples if len(row.observation.text.split()) >= min_words)
    records: Iterable[tuple[Target, Observation]] = ((sample.target, sample.observation) for sample in samples)
    return score(predict_records(model, records))
