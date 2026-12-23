import math
from collections import Counter
from collections.abc import Iterable

from .data import LABELS, Target
from .model import Prediction


def score(results: Iterable[tuple[Target, Prediction]]) -> dict[str, float]:
    actual: Counter[Target] = Counter()
    predicted: Counter[Target] = Counter()
    correct: Counter[Target] = Counter()
    loss = 0.0
    for target, prediction in results:
        actual[target] += 1
        predicted[prediction.sentiment] += 1
        if target == prediction.sentiment:
            correct[target] += 1
        loss -= math.log(max(prediction.probabilities[target], 1e-15))
    count = actual.total()
    if not count:
        raise ValueError("Empty evaluation subset")
    f1 = [2 * correct[y] / max(1, actual[y] + predicted[y]) for y in LABELS]
    return {"accuracy": correct.total() / count, "macro_f1": sum(f1) / len(f1), "log_loss": loss / count}
