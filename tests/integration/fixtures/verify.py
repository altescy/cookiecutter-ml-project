"""Run inside the rendered project after training and batch prediction."""

import csv
import sys

from custom_task.interface.web.app import create_app
from fastapi.testclient import TestClient
from mlflow import MlflowClient

client = MlflowClient()
experiment = client.get_experiment_by_name("custom-task")
assert experiment is not None
(parent,) = client.search_runs([experiment.experiment_id], "tags.mlflow.runName = 'integration'")
assert parent.data.metrics["validation/error"] == 1

with open("input.csv", newline="") as file:
    inputs = [{"x": int(row["x"])} for row in csv.DictReader(file)]
with open("output.csv", newline="") as file:
    expected = [{"estimate": int(row["estimate"])} for row in csv.DictReader(file)]

with TestClient(create_app()) as api:
    assert "custom_task.infrastructure.batch" not in sys.modules
    assert api.post("/predict/batch", json=inputs).json() == expected
    for body, prediction in zip(inputs, expected, strict=True):
        response = api.post("/predict", json=body)
        assert response.status_code == 200
        assert response.json() == prediction
    assert api.post("/predict", json={"x": 7, "request_id": "001"}).status_code == 422
