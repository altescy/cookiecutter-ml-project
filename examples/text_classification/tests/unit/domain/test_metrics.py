import pytest

from text_classification.domain.data import LABELS
from text_classification.domain.metrics import score
from text_classification.domain.model import Prediction


def test_macro_f1() -> None:
    positive = Prediction(sentiment="positive", probabilities={"negative": 0.25, "positive": 0.75})
    assert score((label, positive) for label in LABELS)["macro_f1"] == pytest.approx(1 / 3)
