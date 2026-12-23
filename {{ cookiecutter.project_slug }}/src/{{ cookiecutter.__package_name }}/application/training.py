from collections.abc import Sequence

from ..domain.data import Sample
from ..domain.model import Predictor


def fit(samples: Sequence[Sample]) -> Predictor:
    """Fit on training samples and return a predictor including fitted transformations."""
    raise NotImplementedError
