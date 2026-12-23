from collections.abc import Iterable
from math import log

from .model import Prediction


def score(results: Iterable[tuple[bool, Prediction]]) -> dict[str, float]:
    count = 0
    brier = loss = 0.0
    for actual, prediction in results:
        count += 1
        p = prediction.probability
        brier += (p - actual) ** 2
        loss -= log(max(p if actual else 1 - p, 1e-15))
    if not count:
        raise ValueError("No customers to evaluate")
    return {"brier": brier / count, "log_loss": loss / count, "customers": float(count)}
