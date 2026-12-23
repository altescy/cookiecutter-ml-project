import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_example_sync(tmp_path: Path) -> None:
    for name in ("hooks", "scripts", "{{ cookiecutter.project_slug }}"):
        shutil.copytree(ROOT / name, tmp_path / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(ROOT / "cookiecutter.json", tmp_path / "cookiecutter.json")
    for name in ("bike_demand", "text_classification", "customer_repurchase"):
        project = tmp_path / "examples" / name
        project.mkdir(parents=True)
        for filename in ("uv.lock", "pyproject.toml", ".python-version"):
            shutil.copyfile(ROOT / "examples" / name / filename, project / filename)

    def run(*args: str, success: bool = True) -> str:
        result = subprocess.run(
            [sys.executable, "scripts/sync_examples.py", *args],
            check=False,
            cwd=tmp_path,
            text=True,
            capture_output=True,
        )
        assert result.returncode == (0 if success else 1), result.stdout + result.stderr
        return result.stdout

    bike = tmp_path / "examples/bike_demand"
    text = tmp_path / "examples/text_classification"
    retail = tmp_path / "examples/customer_repurchase"
    local = [
        bike / "README.md",
        bike / "formed.yml",
        bike / ".github/workflows/custom.yml",
        bike / "configs/workflows/data.libsonnet",
        bike / "configs/experiments/baseline.jsonnet",
        bike / "tests/integration/test_forecast.py",
        text / "src/text_classification/domain/model/network.py",
        text / "examples/input.jsonl",
        retail / "configs/sql/baseline.sql",
        retail / "src/customer_repurchase/bootstrap/settings.py",
        bike / "src/bike_demand/interface/web/routes/prediction.py",
    ]
    for path in local:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("local content")

    run()
    run("--check")
    assert "formed[mlflow,torch]" in (text / "pyproject.toml").read_text()
    assert "pytorch-cpu" in (text / "pyproject.toml").read_text()
    assert "text_classification" in (text / "tests/integration/test_architecture.py").read_text()
    assert "customer_repurchase" in (retail / "tests/integration/test_architecture.py").read_text()
    assert not (retail / "tests/unit/interface/web").exists()
    assert not (retail / "src/customer_repurchase/interface/web").exists()
    assert (text / "src/text_classification/interface/web/app.py").is_file()
    assert (bike / "src/bike_demand/interface/web/routes/health.py").is_file()
    shared = retail / "src/customer_repurchase/application/prediction.py"
    original = shared.read_bytes()
    shared.write_text("drift")
    changed = bike / "ruff.toml"
    missing = text / ".github/workflows/ci.yml"
    changed.write_text("local change")
    missing.unlink()
    report = run("--check", success=False)
    assert str(changed) in report and str(missing) in report
    assert str(shared) in report and shared.read_text() == "drift"
    assert changed.read_text() == "local change"
    assert not missing.exists()

    run()
    run("--check")
    assert shared.read_bytes() == original
    assert changed.read_bytes() == (ROOT / "examples/bike_demand/ruff.toml").read_bytes()
    assert missing.is_file()
    assert all(path.read_text() == "local content" for path in local)
    assert "Updating:" not in run()

    lock = text / "uv.lock"
    lock.unlink()
    assert str(text) in run("--check", success=False)
    assert not lock.exists()
