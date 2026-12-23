import sys
from unittest.mock import patch

from formed.commands import main
from mlflow import MlflowClient
from mlflow.entities import Run


def run(config: str, name: str, *args: str) -> Run:
    """Exercise the formed CLI and read the resulting parent run from MLflow."""
    argv = ["formed", "workflow", "run", f"configs/{config}.jsonnet", "--execution-id", name, *args]
    with patch.object(sys, "argv", argv):
        main()
    client = MlflowClient()
    experiment = client.get_experiment_by_name("text_classification")
    assert experiment is not None
    (parent,) = client.search_runs([experiment.experiment_id], f"tags.mlflow.runName = '{name}'")
    assert parent.info.status == "FINISHED"
    return parent


def executed_steps(parent: Run) -> set[str | None]:
    runs = MlflowClient().search_runs([parent.info.experiment_id], f"tags.mlflow.parentRunId = '{parent.info.run_id}'")
    return {run.info.run_name for run in runs}


def artifact_uri(parent: Run) -> str:
    (export,) = MlflowClient().search_runs(
        [parent.info.experiment_id],
        f"tags.mlflow.parentRunId = '{parent.info.run_id}' AND tags.mlflow.runName = 'export'",
    )
    return f"runs:/{export.info.run_id}/artifacts/predictor"
