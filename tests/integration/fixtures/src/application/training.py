from collections.abc import Sequence

from ..domain.data import Sample
from ..domain.model import Offset


def fit(samples: Sequence[Sample]) -> Offset:
    return Offset(samples[0].target - samples[0].observation.x)
