from pathlib import Path

import pytest

from text_classification.application.training.preprocessing import prepare
from text_classification.application.training.trainer import Estimator, fit
from text_classification.domain.data import LABELS
from text_classification.domain.data import split as split_data
from text_classification.domain.features import tokens
from text_classification.infrastructure import dataset


def test_split_and_vocabulary() -> None:
    rows = dataset.load("uci-yelp-v1")
    data = split_data(rows, seed=42, holdout_per_class=50)
    assert len({tuple(tokens(row.observation, [1])) for row in rows}) == len(rows) == 995
    assert len(data.train) == 795
    for part in (data.validation, data.test):
        assert [sum(row.target == label for row in part) for label in LABELS] == [50, 50]
    assert len({row.row_id for row in [*data.train, *data.validation, *data.test]}) == len(rows)
    with pytest.raises(ValueError, match="Duplicate"):
        split_data([*rows, rows[0]], seed=42, holdout_per_class=50)
    alternate = split_data(rows, seed=43, holdout_per_class=50)
    assert alternate.test == data.test
    assert alternate.validation != data.validation
    assert {s.row_id for s in [*alternate.train, *alternate.validation]}.isdisjoint(s.row_id for s in data.test)
    train = prepare(data.train, [1])
    assert set(train.vocabulary) == {word for row in data.train for word in tokens(row.observation, [1])}
    assert any(word not in train.vocabulary for row in data.test for word in tokens(row.observation, [1]))


def test_direct_fit_keeps_checkpoints_private(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    data = split_data(dataset.load(dataset.SNAPSHOT), seed=42, holdout_per_class=50)
    estimator = Estimator(seed=42, embedding_dim=4, batch_size=32, learning_rate=0.01, epochs=2, patience=1)
    fit(prepare(data.train, [1]), estimator, data.validation)
    assert not (tmp_path / "best_state.pth").exists()
