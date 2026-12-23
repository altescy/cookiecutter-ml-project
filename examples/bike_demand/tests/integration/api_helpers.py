import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from bike_demand.domain.model import Prediction
from bike_demand.infrastructure.batch import parse_observation
from bike_demand.interface.web.app import create_app


def assert_prediction_consistency(
    source: Path, expected_uri: str, invalid: dict[str, Any], *, batch_size: int = 2
) -> list[dict[str, str]]:
    """Check CSV order, API values, URI pinning and validation for a small test input."""
    destination = Path("predictions.csv")
    # Run from a serving-only copy with neither training data nor workflow settings.
    serving = Path("serving").resolve()
    shutil.copytree(
        source.parents[1] / "src/bike_demand",
        serving / "bike_demand",
        ignore=shutil.ignore_patterns("*.csv", "*.txt", "__pycache__", "workflow", "dataset.py"),
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "bike_demand.interface.cli.batch",
            str(source),
            str(destination.resolve()),
            "--batch-size",
            str(batch_size),
        ],
        cwd=serving,
        check=True,
    )
    with source.open(newline="", encoding="utf-8") as file:
        inputs = list(csv.DictReader(file))
    with destination.open(newline="", encoding="utf-8") as file:
        outputs = list(csv.DictReader(file))
    assert inputs

    with TestClient(create_app()) as client:
        bodies = [parse_observation(raw).model_dump(mode="json") for raw in inputs]
        batch = client.post("/predict/batch", json=bodies)
        assert batch.status_code == 200
        for raw, body, row, item in zip(inputs, bodies, outputs, batch.json(), strict=True):
            assert {key: row[key] for key in raw} == raw
            response = client.post("/predict", json=body)
            assert response.status_code == 200
            result = response.json()
            assert result["model_uri"] == row["model_uri"] == item["model_uri"] == expected_uri
            for key in Prediction.model_fields:
                value = result[key]
                if isinstance(value, str):
                    assert value == row[key] == item[key]
                else:
                    assert value == pytest.approx(json.loads(row[key]), abs=1e-6)
                    assert value == pytest.approx(item[key], abs=1e-6)
        assert client.post("/predict", json=invalid).status_code == 422
    return outputs
