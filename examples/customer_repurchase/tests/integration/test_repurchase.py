import subprocess
import sys
from datetime import date
from pathlib import Path

import duckdb
import mlflow
import pytest

from customer_repurchase.infrastructure.dataset import read_features, restore_test
from customer_repurchase.infrastructure.model import load

from .helpers import artifact_uri, executed_steps, run


def test_cache_follows_sql_window_and_estimator(experiment_workspace: Path) -> None:
    def validate(experiment: str, name: str) -> set[str | None]:
        parent = run(f"experiments/{experiment}", name, "--step", "validation")
        assert parent.data.metrics["validation/customers"] == 1923
        assert 0 < parent.data.metrics["validation/brier"] < 0.25
        return executed_steps(parent)

    assert validate("baseline", "first") == {"features", "labels", "dataset", "model", "validation"}
    assert validate("baseline", "repeat") == {"validation"}
    sql = Path("configs/sql/baseline.sql")
    sql.write_text(sql.read_text().replace("sum(r.amount)", "max(r.amount)"))
    changed = {"features", "dataset", "model", "validation"}
    assert validate("baseline", "edit") == changed
    assert validate("extended", "more") == changed
    assert validate("long_window", "long") == changed
    assert validate("random_forest", "trees") == {"model", "validation"}


def test_replay_saved_sql_and_score_new_date(experiment_workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parent = run("experiments/long_window", "selected")
    uri = artifact_uri(parent)
    predictor, spec = load(uri)
    assert spec.horizon_days == 30
    with pytest.raises(ValueError, match="overlap"):
        list(restore_test(spec, "2011-09-30"))
    assert spec.query.window_days == 90
    assert spec.columns == ("order_count", "spend", "active_days", "units", "days_since_order")
    for sql in Path("configs/sql").glob("*.sql"):
        sql.write_text("invalid SQL")
    version = mlflow.register_model(uri, "repurchase").version
    client = mlflow.MlflowClient()
    client.set_registered_model_alias("repurchase", "champion", version)
    monkeypatch.setenv("MODEL_URI", "models:/repurchase@champion")
    pinned = f"models:/repurchase/{version}"
    heldout = run("evaluate", "heldout")
    (step,) = client.search_runs([heldout.info.experiment_id], f"tags.mlflow.parentRunId = '{heldout.info.run_id}'")
    assert step.data.params["resolved_model_uri"] == pinned
    assert heldout.data.metrics["test/customers"] == 2151
    assert heldout.data.metrics["test/brier"] == pytest.approx(0.2062, abs=0.001)

    cutoff = date(2011, 12, 1)
    destination = "predictions.duckdb"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "customer_repurchase.interface.cli.batch",
            cutoff.isoformat(),
            destination,
            "--batch-size",
            "73",
        ],
        check=True,
    )
    observations = dict(read_features(spec.query, cutoff))
    with duckdb.connect(destination, read_only=True) as db:
        output = db.execute("SELECT customer_id, probability, as_of, model_uri FROM predictions").fetchall()
    assert len(output) == 2840
    assert {row[0] for row in output} == observations.keys()
    assert all(day == cutoff and model_uri == pinned for _, _, day, model_uri in output)
    expected = predictor.predict([observations[row[0]] for row in output])
    assert [row[1] for row in output] == pytest.approx([p.probability for p in expected])


def test_shorter_horizon_round_trip(experiment_workspace: Path) -> None:
    parent = run("experiments/baseline", "short", "--overrides", '{"steps.labels.horizon_days":14}')
    _, spec = load(artifact_uri(parent))
    assert spec.horizon_days == 14
    assert next(restore_test(spec, "2011-09-15"), None) is not None
    with pytest.raises(ValueError, match="overlap"):
        next(restore_test(spec, "2011-09-14"))
