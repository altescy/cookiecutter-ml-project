from pathlib import Path

import pytest
from formed.settings import FormedSettings


def test_workflow_configuration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MODEL_URI", raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    FormedSettings.from_file(Path(__file__).resolve().parents[2] / "formed.yml")
