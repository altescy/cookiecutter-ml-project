import keyword
import re
import sys
from pathlib import Path

slug = Path.cwd().name
package = slug.replace("-", "_")
if not re.fullmatch(r"[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*", slug) or keyword.iskeyword(package):
    sys.exit("Use a lowercase project slug starting with a letter, with optional hyphens or underscores.")
if package in sys.stdlib_module_names or package in {
    "fastapi",
    "formed",
    "httpx2",
    "mlflow",
    "numpy",
    "pandas",
    "pydantic",
    "pydantic_settings",
    "pytest",
    "sklearn",
    "uvicorn",
}:
    sys.exit(f"The package name {package!r} conflicts with a dependency.")

# The post-generation hook may only remove newly generated web packages.
use_web_api = "{{ cookiecutter.use_web_api }}"
if use_web_api == "no":
    for path in (Path(f"src/{package}/interface/web"), Path("tests/unit/interface/web"), Path("tests/integration/web")):
        if path.exists() or path.is_symlink():
            sys.exit(f"Refusing to remove an existing web package at {path}. Generate into a clean directory.")
