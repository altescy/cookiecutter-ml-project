import shutil
from pathlib import Path

use_web_api = "{{ cookiecutter.use_web_api }}"
if use_web_api == "no":
    for path in (
        Path("src/{{ cookiecutter.__package_name }}/interface/web"),
        Path("tests/unit/interface/web"),
        Path("tests/integration/web"),
    ):
        shutil.rmtree(path)
