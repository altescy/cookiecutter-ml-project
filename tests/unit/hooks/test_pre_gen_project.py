import runpy
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[3] / "hooks/pre_gen_project.py"


@pytest.mark.parametrize("slug", ["httpx2", "class", "bad name", "sklearn", "json", "pydantic-settings", "bad--slug"])
def test_forbidden_package_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slug: str) -> None:
    project = tmp_path / slug
    project.mkdir()
    monkeypatch.chdir(project)
    with pytest.raises(SystemExit):
        runpy.run_path(str(HOOK))
