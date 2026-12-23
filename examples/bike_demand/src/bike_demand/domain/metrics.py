from collections.abc import Iterable, Sequence
from math import sqrt

from .data import Target
from .model import Prediction


def score(results: Iterable[tuple[Target, Prediction]], names: Sequence[str]) -> dict[str, float]:
    """Compute errors and the target variance in one pass."""
    count = 0
    absolute = squared = mean = variance_sum = 0.0
    for target, prediction in results:
        count += 1
        error = target - prediction.expected_rentals
        absolute += abs(error)
        squared += error * error
        delta = target - mean
        mean += delta / count
        variance_sum += delta * (target - mean)
    if not count:
        raise ValueError("Empty evaluation subset")
    scores = {"mae": absolute / count, "rmse": sqrt(squared / count)}
    if "r2" in names:
        if count < 2:
            raise ValueError("R2 requires at least two samples")
        scores["r2"] = 1 - squared / variance_sum if variance_sum else float(squared == 0)
    return {name: scores[name] for name in names}
