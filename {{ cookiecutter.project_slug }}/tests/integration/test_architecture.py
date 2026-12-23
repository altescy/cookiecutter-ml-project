"""Keep task code independent of external adapters."""

import ast
from importlib.util import resolve_name
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "{{ cookiecutter.__package_name }}"
FORBIDDEN = {
    "domain": {"application", "infrastructure", "interface", "bootstrap"},
    "application": {"infrastructure", "interface", "bootstrap"},
    "infrastructure": {"interface", "bootstrap"},
    "bootstrap": {"interface"},
    "interface": {"infrastructure"},
}


def test_dependency_direction() -> None:
    for layer, default in FORBIDDEN.items():
        for path in (PACKAGE / layer).rglob("*.py"):
            # Formed wires the workflow. Serving uses the container instead.
            module = path.relative_to(PACKAGE).with_suffix("").parts[:2]
            forbidden = default
            if module == ("bootstrap", "container"):
                forbidden = set(FORBIDDEN) - {"domain"}
            elif module == ("interface", "workflow"):
                forbidden = {"bootstrap"}
            scope = ".".join(path.parent.relative_to(PACKAGE.parent).parts)
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom):
                    base = resolve_name("." * node.level + (node.module or ""), scope)
                    imports = [f"{base}.{alias.name}" for alias in node.names]
                elif isinstance(node, ast.Import):
                    imports = [alias.name for alias in node.names]
                else:
                    continue
                for name in imports:
                    root, _, rest = name.partition(".")
                    if root == PACKAGE.name:
                        assert rest.split(".")[0] not in forbidden, f"{path}:{node.lineno} imports {name}"
