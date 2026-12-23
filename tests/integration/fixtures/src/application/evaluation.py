from collections.abc import Iterable

from ..domain.data import Sample
from ..domain.model import Predictor


def evaluate(model: Predictor, samples: Iterable[Sample]) -> dict[str, float]:
    (sample,) = samples
    (result,) = model.predict([sample.observation])
    return {"error": abs(result.estimate - sample.target)}
