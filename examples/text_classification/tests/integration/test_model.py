from pathlib import Path

import pytest
from mlflow.models import Model

from text_classification.domain.data import Observation
from text_classification.domain.model.network import Classifier
from text_classification.domain.model.predictor import SentimentPredictor
from text_classification.infrastructure.model import load_predictor, save


def test_label_order_survives_export(tmp_path: Path) -> None:
    example = Observation(text="good")
    predictor = SentimentPredictor({"good": 1}, Classifier(1, 4, 2).eval(), [1], ("positive", "negative"))
    path = tmp_path / "predictor"
    save(predictor, example, path, {})
    restored = load_predictor(str(path))
    assert restored.labels == predictor.labels
    assert restored.predict([example]) == predictor.predict([example])

    model = Model.load(str(path))
    del model.flavors["sentiment"]["labels"]
    model.save(str(path / "MLmodel"))
    with pytest.raises(ValueError, match="labels"):
        load_predictor(str(path))
