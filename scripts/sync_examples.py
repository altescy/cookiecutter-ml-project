"""Render the shared parts of the standalone examples and check or update them."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from cookiecutter.main import cookiecutter

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = {"bike_demand": "yes", "text_classification": "yes", "customer_repurchase": "no"}
SHARED = (
    ".github/workflows/ci.yml",
    ".gitignore",
    "Makefile",
    "pyrightconfig.json",
    "pytest.ini",
    "ruff.toml",
    "tests/integration/test_architecture.py",
    "tests/unit/application/test_prediction.py",
    "tests/unit/application/test_batch.py",
    "tests/unit/interface/cli/test_batch.py",
)
SHARED_SOURCES = (
    "domain/batch.py",
    "application/batch.py",
    "application/prediction.py",
    "interface/cli/batch.py",
)
WEB_SOURCES = ("interface/web/app.py", "interface/web/routes/health.py")
WEB_TESTS = ("tests/unit/interface/web/routes/test_health.py",)


def render(name: str, directory: Path) -> Path:
    config = directory / "cookiecutter.yml"
    config.write_text(json.dumps({"replay_dir": str(directory / "replay")}))
    return Path(
        cookiecutter(
            str(ROOT),
            no_input=True,
            config_file=str(config),
            output_dir=str(directory),
            extra_context={
                "project_name": name.replace("_", " ").title(),
                "project_slug": name,
                "python_version": (ROOT / "examples" / name / ".python-version").read_text().strip(),
                "use_web_api": EXAMPLES[name],
            },
        )
    )


def synchronize(rendered: Path, project: Path, *, check: bool) -> bool:
    clean = True
    web = EXAMPLES[project.name] == "yes"
    sources = SHARED_SOURCES + (WEB_SOURCES if web else ())
    files = SHARED + (WEB_TESTS if web else ()) + tuple(f"src/{project.name}/{name}" for name in sources)
    for relative in files:
        source, target = rendered / relative, project / relative
        if target.is_file() and source.read_bytes() == target.read_bytes():
            continue
        if check:
            print(f"{'Changed' if target.exists() else 'Missing'}: {target}")
            clean = False
        else:
            print(f"Updating: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)

    return clean


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Report differences without changing examples")
    args = parser.parse_args()
    clean = True
    with TemporaryDirectory() as directory:
        for name in EXAMPLES:
            project = ROOT / "examples" / name
            rendered = render(name, Path(directory))
            if not synchronize(rendered, project, check=args.check):
                clean = False
                continue
            command = ["uv", "lock"]
            if args.check:
                command.append("--check")
            if subprocess.run(command, check=False, cwd=project).returncode:
                print(f"Lock check or resolution failed for {project}")
                clean = False
    if not clean and args.check:
        print("Run 'make sync-examples' and review the changes.", file=sys.stderr)
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main())
