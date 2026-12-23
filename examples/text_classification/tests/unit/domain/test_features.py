from text_classification.domain.data import Observation
from text_classification.domain.features import tokens


def test_features_and_metrics() -> None:
    assert tokens(Observation(text="It's really good!"), [2]) == ["it's really", "really good"]
