from collections.abc import Iterable
from datetime import date

from ..domain.data import Sample
from ..domain.metrics import score
from ..domain.model import Predictor
from .prediction import predict_records


def evaluate(
    model: Predictor, samples: Iterable[Sample], names: list[str], *, start: str | None = None, end: str | None = None
) -> dict[str, float]:
    lower = date.fromisoformat(start) if start else date.min
    upper = date.fromisoformat(end) if end else date.max
    samples = (row for row in samples if lower <= row.observation.date < upper)
    records = ((sample.target, sample.observation) for sample in samples)
    return score(predict_records(model, records), names)
