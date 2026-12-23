"""Save and restore a fitted predictor using a task-specific format.

Add save here when exporting models. Persist fitted transforms and any
input definitions needed to reproduce predictions. If readers need that
metadata, return it with the predictor and wire both in bootstrap/factory.py.
"""

from ..domain.model import Predictor


def load_predictor(uri: str) -> Predictor:
    """Restore the same predictor from a model URI."""
    raise NotImplementedError
