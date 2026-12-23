import sys
from contextlib import nullcontext
from unittest.mock import Mock

import pytest

from {{ cookiecutter.__package_name }}.interface.cli import batch


def test_cli_passes_locations_to_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    container, run = Mock(), Mock()
    monkeypatch.setenv("MODEL_URI", "models:/test/1")
    build = Mock(return_value=nullcontext(container))
    monkeypatch.setattr(batch, "build_batch_container", build)
    monkeypatch.setattr(batch, "run_batch", run)
    monkeypatch.setattr(sys, "argv", ["batch", "store://input", "table:output", "--batch-size", "7"])
    batch.main()
    build.assert_called_once_with(batch.AppSettings(), "store://input", "table:output")
    run.assert_called_once_with(container.predictor, container.reader, container.writer, 7)
