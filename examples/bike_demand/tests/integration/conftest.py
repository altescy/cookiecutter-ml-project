import shutil
from pathlib import Path

import pytest
from formed.settings import load_formed_settings


@pytest.fixture
def experiment_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Use private caches, configuration, artifacts and tracking state for a workflow test."""
    root = Path(__file__).resolve().parents[2]
    load_formed_settings.cache_clear()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.delenv("MLFLOW_REGISTRY_URI", raising=False)
    monkeypatch.delenv("MODEL_URI", raising=False)
    shutil.copyfile(root / "formed.yml", "formed.yml")
    shutil.copytree(root / "configs", "configs")
    return tmp_path
