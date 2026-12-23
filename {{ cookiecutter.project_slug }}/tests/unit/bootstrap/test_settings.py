import pytest
from pydantic import ValidationError

from {{ cookiecutter.__package_name }}.bootstrap.settings import AppSettings


def test_model_uri_required_for_serving(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MODEL_URI", raising=False)
    with pytest.raises(ValidationError, match="model_uri"):
        AppSettings()
    monkeypatch.setenv("MODEL_URI", "  ")
    with pytest.raises(ValidationError, match="model_uri"):
        AppSettings()
