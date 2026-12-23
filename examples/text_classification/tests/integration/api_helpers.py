import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from text_classification.domain.model import Prediction
from text_classification.interface.web.app import create_app


def assert_prediction_consistency(
    source: Path, expected_uri: str, invalid: dict[str, Any], *, batch_size: int = 2
) -> list[dict[str, Any]]:
    """Check JSON Lines order, API values, URI pinning and validation for a small test input."""
    destination = Path("predictions.jsonl")
    # Run from a serving-only copy with neither training data nor workflow settings.
    serving = Path("serving").resolve()
    shutil.copytree(
        source.parents[1] / "src/text_classification",
        serving / "text_classification",
        ignore=shutil.ignore_patterns("*.csv", "*.txt", "__pycache__", "workflow", "dataset.py"),
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "text_classification.interface.cli.batch",
            str(source),
            str(destination.resolve()),
            "--batch-size",
            str(batch_size),
        ],
        cwd=serving,
        check=True,
    )
    inputs = [json.loads(line) for line in source.read_text().splitlines()]
    outputs = [json.loads(line) for line in destination.read_text().splitlines()]
    assert inputs

    with TestClient(create_app()) as client:
        bodies = [{"text": raw["text"]} for raw in inputs]
        batch = client.post("/predict/batch", json=bodies)
        assert batch.status_code == 200
        for raw, body, row, item in zip(inputs, bodies, outputs, batch.json(), strict=True):
            assert raw["request_id"] == row["request_id"]
            response = client.post("/predict", json=body)
            assert response.status_code == 200
            result = response.json()
            assert result["model_uri"] == row["model_uri"] == item["model_uri"] == expected_uri
            for key in Prediction.model_fields:
                value = result[key]
                if isinstance(value, str):
                    assert value == row[key] == item[key]
                else:
                    assert value == pytest.approx(row[key], abs=1e-6)
                    assert value == pytest.approx(item[key], abs=1e-6)
        assert client.post("/predict", json=invalid).status_code == 422
    return outputs
