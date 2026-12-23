from text_classification.application.training.preprocessing import prepare
from text_classification.domain.data import Observation, Sample


def test_collate_uses_only_training_vocabulary() -> None:
    train = (Sample("one", Observation(text="great"), "positive"),)
    prepared = prepare(train, [1])
    assert prepared.samples is train
    inputs, labels = prepared.collate((Sample("two", Observation(text="unknown great"), "negative"),))
    assert inputs.tolist() == [[0, 1]]
    assert labels.tolist() == [0]
    assert prepared.vocabulary == {"great": 1}
