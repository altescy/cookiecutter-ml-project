import json
import os
import runpy
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest
from cookiecutter.exceptions import FailedHookException
from cookiecutter.main import cookiecutter

ROOT = Path(__file__).resolve().parents[2]


def bake(directory: Path, **context: str) -> Path:
    config = directory / "cookiecutter-config.yml"
    config.write_text(json.dumps({"replay_dir": str(directory / "replay")}))
    project = cookiecutter(
        str(ROOT),
        no_input=True,
        extra_context=context,
        config_file=str(config),
        output_dir=str(directory),
    )
    return Path(project)


def test_defaults(tmp_path: Path) -> None:
    project = bake(tmp_path)
    assert project.name == "my_ml_project"
    assert not (project / "src/my_ml_project/interface/web").exists()
    assert not (project / "tests/unit/interface/web").exists()
    assert not (project / "tests/integration/web").exists()
    assert (project / ".python-version").read_text().strip() == "3.13"
    assert not list(project.rglob("*.csv"))
    package = project / "src/my_ml_project"
    assert {p.name for p in package.iterdir() if p.is_dir()} == {
        "domain",
        "application",
        "infrastructure",
        "interface",
        "bootstrap",
    }
    assert not list(project.rglob("*.jsonnet"))
    assert not list(project.rglob("*.libsonnet"))
    assert not list(project.rglob("*.sql"))
    forbidden = (
        "iris",
        "sepal",
        "petal",
        "bike_demand",
        "sklearn",
        "skops",
        "text_classification",
        "torch",
        "yelp",
        "customer_repurchase",
        "duckdb",
    )
    for path in project.rglob("*"):
        if path.is_file():
            text = path.read_text().lower()
            assert all(name not in text for name in forbidden), path


def test_web_disabled_preserves_existing_files(tmp_path: Path) -> None:
    project = bake(tmp_path, use_web_api="yes")
    custom = project / "src/my_ml_project/interface/web/routes/custom.py"
    custom.write_text("# User route\n")
    with pytest.raises(FailedHookException):
        cookiecutter(
            str(ROOT),
            no_input=True,
            overwrite_if_exists=True,
            extra_context={"use_web_api": "no"},
            config_file=str(tmp_path / "cookiecutter-config.yml"),
            output_dir=str(tmp_path),
        )
    assert custom.read_text() == "# User route\n"


def test_unit_tests_mirror_source_packages(tmp_path: Path) -> None:
    projects = [
        bake(tmp_path, project_slug="batch_only", use_web_api="no"),
        bake(tmp_path, project_slug="with_web", use_web_api="yes"),
        ROOT / "examples/bike_demand",
        ROOT / "examples/text_classification",
        ROOT / "examples/customer_repurchase",
    ]
    for project in projects:
        source = project / "src" / project.name
        unit = project / "tests/unit"
        assert (source / "interface/cli/batch.py").is_file()
        assert (source / "interface/workflow/steps.py").is_file()
        assert {p.name for p in (source / "interface").glob("*.py")} == {"__init__.py"}
        assert (project / "tests/integration").is_dir()
        assert {p.relative_to(unit) for p in unit.rglob("__init__.py")} == {
            p.relative_to(source) for p in source.rglob("__init__.py")
        }
        for test in unit.rglob("test_*.py"):
            module = source / test.parent.relative_to(unit) / test.stem.removeprefix("test_")
            assert module.with_suffix(".py").is_file() or (module / "__init__.py").is_file(), test


def test_dependency_guard(tmp_path: Path) -> None:
    project = bake(tmp_path, use_web_api="yes")
    check = runpy.run_path(str(project / "tests/integration/test_architecture.py"))["test_dependency_direction"]
    check()
    for module, statement in (
        ("domain/features.py", "from ..infrastructure import dataset"),
        ("application/training.py", "import my_ml_project.bootstrap.container"),
        ("bootstrap/container.py", "from ..interface.cli import batch"),
        ("bootstrap/container.py", "from ..infrastructure.model import load_predictor"),
        ("bootstrap/container.py", "from ..application import prediction"),
        ("bootstrap/container.py", "from .settings import AppSettings"),
        ("bootstrap/factory.py", "from ..interface.cli import batch"),
        ("interface/web/routes/prediction.py", "from ....infrastructure import model"),
        ("interface/cli/batch.py", "from ...infrastructure import model"),
        ("interface/workflow/steps.py", "from ...bootstrap import settings"),
    ):
        path = project / "src/my_ml_project" / module
        original = path.read_text()
        path.write_text(statement)
        with pytest.raises(AssertionError, match=path.name):
            check()
        path.write_text(original)

    worker = project / "src/my_ml_project/interface/worker.py"
    worker.write_text("from ..infrastructure import model")
    with pytest.raises(AssertionError, match=worker.name):
        check()


def test_invalid_package_name(tmp_path: Path) -> None:
    slug = "123example"
    with pytest.raises(FailedHookException):
        bake(tmp_path, project_slug=slug)
    assert not (tmp_path / slug).exists()


@pytest.mark.parametrize("api", ["yes", "no"])
def test_generated_project(tmp_path: Path, api: str) -> None:
    python = os.environ.get("TEMPLATE_PYTHON", "3.13")
    project = bake(
        tmp_path,
        project_name="Custom Task",
        project_slug="custom-task",
        python_version=python,
        use_web_api=api,
    )
    assert project.name == "custom-task"
    assert (project / ".python-version").read_text().strip() == python
    assert (project / "src/custom_task/interface/web").exists() == (api == "yes")
    assert (project / "tests/integration/web/test_app.py").exists() == (api == "yes")
    assert (project / "tests/unit/interface/web").exists() == (api == "yes")
    assert "csv" not in (project / "src/custom_task/interface/cli/batch.py").read_text()
    config = tomllib.loads((project / "pyproject.toml").read_text())
    assert config["project"]["requires-python"] == f">={python},<3.16"
    dependencies = config["project"]["dependencies"]
    assert any(dep.startswith("pydantic-settings") for dep in dependencies)
    assert any(dep.startswith("fastapi") for dep in dependencies) == (api == "yes")
    assert any(dep.startswith("uvicorn") for dep in dependencies) == (api == "yes")
    assert any(dep.startswith("httpx2") for dep in config["dependency-groups"]["dev"]) == (api == "yes")
    assert not any(dep.startswith(("scikit-learn", "pandas", "skops", "torch", "safetensors")) for dep in dependencies)
    assert f'python-version: "{python}"' in (project / ".github/workflows/ci.yml").read_text()
    for path in project.rglob("*"):
        if path.is_file():
            assert "cookiecutter." not in path.read_text(), path

    env = check_project(project, python)
    exercise_task(project, env, web=api == "yes")


def exercise_task(project: Path, env: dict[str, str], *, web: bool) -> None:
    """Implement a tiny task only in the rendered project and exercise its real entry points."""
    package = project / "src/custom_task"
    fixtures = Path(__file__).parent / "fixtures"
    shutil.copytree(fixtures / "src", package, dirs_exist_ok=True)
    settings = project / "formed.yml"
    settings.write_text(
        settings.read_text().replace(
            "required_modules:", "required_modules:\n  - custom_task.interface.workflow.export"
        )
    )
    configs = project / "configs/experiments"
    snippet = (configs / "README.md").read_text().split("```jsonnet\n")[1].split("```")[0]
    (configs / "baseline.jsonnet").write_text(snippet)
    shutil.copyfile(fixtures / "train.jsonnet", configs / "train.jsonnet")
    env = {**env, "MLFLOW_TRACKING_URI": "sqlite:///mlflow.db"}
    env.pop("MODEL_URI", None)
    env.pop("MLFLOW_REGISTRY_URI", None)

    def run(*args: str) -> None:
        subprocess.run(["uv", "run", *args], cwd=project, env=env, check=True, timeout=180)

    if web:
        shutil.copyfile(fixtures / "verify.py", project / "tests/integration/verify.py")
    run("pyright")
    run("pytest", "-q")
    session = (project / "README.md").read_text().split("```python\n")[1].split("```")[0]
    run("python", "-c", session + '\nassert scores == {"error": 1}')
    run("formed", "workflow", "visualize", "configs/experiments/baseline.jsonnet")
    run("formed", "workflow", "run", "configs/experiments/baseline.jsonnet", "--step", "validation")
    run("formed", "workflow", "run", "configs/experiments/train.jsonnet", "--execution-id", "integration")
    env["MODEL_URI"] = "offset.txt"
    source, output = project / "input.csv", project / "output.csv"
    source.write_text("request_id,x\n001,7\n002,8\n")
    run("python", "-m", "custom_task.interface.cli.batch", source.name, output.name, "--batch-size", "1")
    assert output.read_text() == "request_id,estimate\n001,10\n002,11\n"
    if web:
        run("python", "tests/integration/verify.py")
    snippets = (project / "README.md").read_text().split("```python\n")
    serving = snippets[2].split("```")[0]
    run("python", "-c", serving + "\nassert predictor.value == 3")
    batch = snippets[3].split("```")[0].replace('"SOURCE"', '"input.csv"').replace('"DESTINATION"', '"session.csv"')
    run("python", "-c", batch)
    assert (project / "session.csv").read_bytes() == output.read_bytes()


@pytest.mark.parametrize(
    "example,source,test",
    [
        ("bike_demand", "daily.csv", "integration/test_forecast.py"),
        ("text_classification", "yelp_labelled.txt", "integration/test_sentiment.py"),
        ("customer_repurchase", "orders.parquet", "integration/test_repurchase.py"),
    ],
)
def test_example(tmp_path: Path, example: str, source: str, test: str) -> None:
    project = ROOT / "examples" / example
    python = os.environ.get("TEMPLATE_PYTHON", (project / ".python-version").read_text().strip())
    assert (project / "uv.lock").is_file()
    assert (project / ".github/workflows/ci.yml").is_file()
    assert (project / f"src/{example}/{source}").is_file()
    assert (project / "src" / example / "interface/web").is_dir() == (example != "customer_repurchase")
    assert (project / "tests" / test).is_file()
    check_project(project, python, environment=tmp_path / "venv")


def check_project(project: Path, python: str, *, environment: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for key in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "UV_PROJECT"):
        env.pop(key, None)
    env["UV_PYTHON"] = python
    if environment is not None:
        env["UV_PROJECT_ENVIRONMENT"] = str(environment)
        env["UV_LOCKED"] = "true"
    for command in (["uv", "sync"], ["make", "all"]):
        result = subprocess.run(command, check=False, cwd=project, env=env, text=True, capture_output=True, timeout=600)
        assert result.returncode == 0, result.stdout + result.stderr
    return env
