from datetime import date
from pathlib import Path
from unittest.mock import patch

import mlflow
import pytest

from bike_demand.application import evaluation
from bike_demand.domain.data import Observation
from bike_demand.domain.data import split as split_data
from bike_demand.domain.features import Lag
from bike_demand.infrastructure import dataset, model

from .api_helpers import assert_prediction_consistency
from .helpers import artifact_uri, executed_steps, run

ROOT = Path(__file__).resolve().parents[2]


def test_compare_and_reuse_features(experiment_workspace: Path) -> None:
    baseline = run("experiments/baseline", "baseline", "--step", "validation")
    reference = run("experiments/moving_average", "mean")
    assert reference.data.metrics["validation/mae"] == pytest.approx(699.9783, abs=0.01)
    history = run("experiments/history", "history", "--step", "validation")
    assert history.data.metrics["validation/mae"] == pytest.approx(706.34, abs=0.01)
    assert history.data.metrics["validation/mae"] < baseline.data.metrics["validation/mae"]
    cached = run("experiments/history", "repeat", "--step", "validation")
    assert executed_steps(cached) == {"validation"}
    assert cached.data.metrics["validation/mae"] == history.data.metrics["validation/mae"]

    alternate = run(
        "experiments/history", "alpha", "--step", "validation", "--overrides", '{"steps.model.estimator.alpha":5}'
    )
    assert executed_steps(alternate) == {"model", "validation"}


def test_elastic_net(experiment_workspace: Path) -> None:
    elastic = run("experiments/elastic_net", "elastic")
    assert "validation/r2" in elastic.data.metrics
    assert model.metadata(artifact_uri(elastic))["split"]["lookback"] == 30
    predictor = model.load_predictor(artifact_uri(elastic))
    assert predictor.predict([Observation(date=date(2012, 12, 20), history=(3000,) * 30)])[0].expected_rentals > 0


def test_lag_override_round_trip(experiment_workspace: Path) -> None:
    from bike_demand.interface.workflow import steps

    with patch.object(steps, "save", wraps=steps.save) as saved:
        changed_lag = run("experiments/baseline", "lag30", "--overrides", '{"steps.prepared.features.0.days":30}')
    restored = model.load_predictor(artifact_uri(changed_lag))
    assert restored.features == [Lag(30)]
    with patch.object(model, "metadata", return_value={}), pytest.raises(ValueError, match="Incompatible"):
        model.load_predictor(artifact_uri(changed_lag))
    data = split_data(dataset.load(dataset.SNAPSHOT), **model.metadata(artifact_uri(changed_lag))["split"])
    observations = [s.observation for s in data.validation]
    assert saved.call_args is not None
    trained = saved.call_args.args[0]
    assert restored.predict(observations) == trained.predict(observations)
    scores = evaluation.evaluate(restored, data.validation, ["mae", "rmse"])
    for name, value in scores.items():
        assert value == pytest.approx(changed_lag.data.metrics[f"validation/{name}"])


def test_evaluate_and_serve(experiment_workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:

    history = run("experiments/history", "history")
    client = mlflow.MlflowClient()
    assert not client.search_registered_models()
    uri = artifact_uri(history)
    settings = model.metadata(uri)
    assert settings["split"]["lookback"] == 30
    assert "test_ids" not in settings and len(settings["test_ids_sha256"]) == 64
    monkeypatch.setenv("MODEL_URI", uri)
    Path("configs/experiments/baseline.libsonnet").write_text("error 'unexpected training config dependency'")
    assert run("evaluate", "heldout").data.metrics["test/mae"] == pytest.approx(941.89, abs=0.1)
    november = run("evaluate_november", "november")
    assert november.data.metrics["test/mae"] == pytest.approx(808.70, abs=0.1)
    assert "test/r2" in november.data.metrics
    registered = mlflow.register_model(uri, "bike_demand")
    client.set_registered_model_alias("bike_demand", "champion", registered.version)
    monkeypatch.setenv("MODEL_URI", "models:/bike_demand@champion")
    parent = run("evaluate", "alias-test")
    (step,) = client.search_runs(
        [parent.info.experiment_id],
        f"tags.mlflow.parentRunId = '{parent.info.run_id}' AND tags.mlflow.runName = 'test'",
    )
    assert step.data.params["resolved_model_uri"] == f"models:/bike_demand/{registered.version}"
    rows = assert_prediction_consistency(
        ROOT / "examples/input.csv",
        f"models:/bike_demand/{registered.version}",
        {"date": "2012-12-29", "history": [1, 2]},
    )
    assert float(rows[0]["expected_rentals"]) == pytest.approx(2282.96, abs=0.01)

    with monkeypatch.context() as patch_version:
        patch_version.setattr(model, "FEATURE_VERSION", "features-v2")
        with pytest.raises(ValueError, match="Incompatible"):
            model.load_predictor(uri)
