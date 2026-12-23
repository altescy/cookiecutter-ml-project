from pathlib import Path
from unittest.mock import patch

import mlflow
import pytest

from text_classification.application.batch import run_batch
from text_classification.application.evaluation import evaluate
from text_classification.domain.data import LABELS
from text_classification.domain.data import split as split_data
from text_classification.infrastructure import dataset
from text_classification.infrastructure.batch import open_batch
from text_classification.infrastructure.model import load_predictor

from .api_helpers import assert_prediction_consistency
from .helpers import artifact_uri, executed_steps, run

ROOT = Path(__file__).resolve().parents[2]


def test_compare_and_reuse_vocabulary(experiment_workspace: Path) -> None:
    words = run("experiments/words", "words", "--step", "validation")
    bigrams = run("experiments/bigrams", "pairs", "--step", "validation")
    early = run("experiments/early_stopping", "early", "--step", "validation")
    assert executed_steps(early) == {"model", "validation"}
    override = run(
        "experiments/words", "patience", "--step", "validation", "--overrides", '{"steps.model.estimator.patience":2}'
    )
    assert executed_steps(override) == {"model", "validation"}
    for parent in (words, bigrams, early, override):
        scores = parent.data.metrics
        assert scores["validation/log_loss"] > 0
        assert scores["validation/accuracy"] > 0.55
        assert scores["validation/macro_f1"] > 0.55


def test_override_round_trip(experiment_workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from text_classification.interface.workflow import steps

    with patch.object(steps, "save", wraps=steps.save) as saved:
        modified = run(
            "experiments/words", "modified", "--overrides", '{"steps.dataset.seed":43,"steps.prepared.ngrams.0":2}'
        )
    changed = load_predictor(artifact_uri(modified))
    assert changed.ngrams == [2]
    split = split_data(dataset.load(dataset.SNAPSHOT), 43, 50)
    observations = [s.observation for s in split.validation]
    assert saved.call_args is not None
    trained = saved.call_args.args[0]
    assert changed.predict(observations) == trained.predict(observations)
    for name, value in evaluate(changed, split.validation).items():
        assert value == pytest.approx(modified.data.metrics[f"validation/{name}"])
    monkeypatch.setenv("MODEL_URI", artifact_uri(modified))
    assert run("evaluate", "modified-test").data.metrics["test/accuracy"] == pytest.approx(
        evaluate(changed, split.test)["accuracy"]
    )


def test_evaluate_and_serve(experiment_workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from text_classification.interface.workflow import steps

    bigrams = run("experiments/bigrams", "pairs")
    client = mlflow.MlflowClient()
    assert not client.search_registered_models()
    uri = artifact_uri(bigrams)
    monkeypatch.setenv("MODEL_URI", uri)
    assert run("evaluate", "heldout").data.metrics["test/accuracy"] > 0.55
    assert "test/log_loss" in run("evaluate_long", "long").data.metrics

    model = load_predictor(uri)
    assert model.ngrams == [1, 2]
    data = split_data(dataset.load("uci-yelp-v1"), 42, 50)
    assert evaluate(model, data.validation)["accuracy"] == pytest.approx(bigrams.data.metrics["validation/accuracy"])
    registered = mlflow.register_model(uri, "text_classification")
    client.set_registered_model_alias("text_classification", "champion", registered.version)
    monkeypatch.setenv("MODEL_URI", "models:/text_classification@champion")
    parent = run("evaluate", "alias-test")
    (step,) = client.search_runs(
        [parent.info.experiment_id],
        f"tags.mlflow.parentRunId = '{parent.info.run_id}' AND tags.mlflow.runName = 'test'",
    )
    assert step.data.params["resolved_model_uri"] == f"models:/text_classification/{registered.version}"
    rows = assert_prediction_consistency(
        ROOT / "examples/input.jsonl", f"models:/text_classification/{registered.version}", {"text": "  "}
    )
    assert {row["sentiment"] for row in rows} == set(LABELS)
    for row in rows:
        assert sum(row["probabilities"].values()) == pytest.approx(1)
    bad_input = Path("invalid.jsonl")
    bad_input.write_text('{"request_id":"1","text":"First review"}\n{"request_id":"2","text":"   "}\n')
    output = Path("predictions.jsonl")
    previous = output.read_bytes()
    with pytest.raises(ValueError), open_batch(str(bad_input), str(output), uri) as (reader, writer):
        run_batch(model, reader, writer, batch_size=1)
    assert output.read_bytes() == previous

    with monkeypatch.context() as patch_version:
        patch_version.setattr("text_classification.infrastructure.model.MODEL_VERSION", "model-v2")
        with pytest.raises(ValueError, match="Incompatible"):
            load_predictor(uri)

    original = steps.metadata(uri)
    assert "test_ids" not in original and len(original["test_ids_sha256"]) == 64
    monkeypatch.setattr(
        steps, "metadata", lambda _: {**original, "split": {"seed": 42, "test_seed": 43, "holdout_per_class": 50}}
    )
    with pytest.raises(ValueError, match="original test split"):
        steps.heldout(uri)
