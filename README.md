# Cookiecutter ML Project

A [Cookiecutter](https://github.com/cookiecutter/cookiecutter) template for
Python ML projects with [formed](https://github.com/altescy/formed),
Jsonnet and [MLflow](https://mlflow.org/). Batch jobs and an optional FastAPI
service share one prediction interface. Each project includes uv, Ruff,
Pyright, pytest and a GitHub Actions workflow.

The generated project leaves the data, features, model and experiments to
you. To train a model immediately, [run a reference implementation](#run-the-reference-implementations).

## Generate a project

Install Git and [uv](https://docs.astral.sh/uv/). Run this command in the
directory where you want to create your project. The template comes directly
from GitHub.

```sh
uvx cookiecutter gh:altescy/cookiecutter-ml-project
```

Answer the prompts and allow Cookiecutter to run the template hooks.
Accepting all defaults creates `my_ml_project/`. To skip the prompts, use
one of these commands instead.

**Batch only, with all defaults**

```sh
uvx cookiecutter gh:altescy/cookiecutter-ml-project --no-input
```

**Batch and FastAPI, with a custom project name**

```sh
uvx cookiecutter gh:altescy/cookiecutter-ml-project --no-input \
    project_name="Demand Forecast" python_version=3.15 use_web_api=yes
```

### Check the generated project

The following commands use the default project and require Make. For the
FastAPI example above, replace both occurrences of `my_ml_project` with
`demand_forecast`.

```sh
cd my_ml_project
uv sync
make all
uv run python -m my_ml_project.interface.cli.batch --help
```

The checks exercise the scaffold without training a model. Commit the
generated `uv.lock` in your new project. Follow its README to define
`Observation` in `src/<package>/domain/data.py`, implement training and
evaluation, and add your first Jsonnet workflow in `configs/experiments/`.

### Template options

| Option | Default | Purpose |
| --- | --- | --- |
| `project_name` | My ML Project | Display name |
| `project_slug` | Derived from the name | Directory, distribution and MLflow experiment. Hyphens become underscores in the Python package. |
| `python_version` | 3.13 | Choose 3.12, 3.13, 3.14 or 3.15. |
| `use_web_api` | no | Choose `yes` to generate `interface/web/`, API tests and direct dependencies for FastAPI, Uvicorn and the test client. |

Use a fresh destination. The hooks validate the project name and remove
the web package and its tests when `use_web_api=no`. MLflow may still
install FastAPI and Uvicorn as transitive dependencies.

## Where code belongs

Keep one package per project and mirror these five areas in `tests/unit/`.
Put cross-package tests in `tests/integration/`.

| Package | Responsibility | Example change |
| --- | --- | --- |
| `domain` | Data, split rules, predictors, metrics and batch contracts | Add a lag feature |
| `application` | Training, evaluation and prediction use cases | Fit a vocabulary using training rows |
| `infrastructure` | Read snapshots, persist models and adapt batch I/O | Load data from a warehouse |
| `bootstrap` | Validate runtime settings and build serving dependencies | Configure a model loader or a client |
| `interface` | Group entry points in `cli/`, `web/` and `workflow/` | Add a command, HTTP route or formed step |

The [architecture guide](docs/architecture.md) maps each module to its
responsibility and explains how to extend it. The only predictor method
is `predict(observations)`. `bootstrap/factory.py` loads the model once per
job or API worker. A frozen `Container` holds the predictor. A `BatchContainer`
also holds the reader and writer for one job. Training uses formed step
inputs and runs without `MODEL_URI`.

## Run the reference implementations

Each example is a standalone project with data, a lockfile, tests and CI.
The linked guides cover training, evaluation, model export and inference.

| Project | What to try | Batch I/O | HTTP |
| --- | --- | --- | --- |
| [Next-day bike demand](examples/bike_demand/README.md) | Compare lag features, moving averages, Ridge and Elastic Net on UCI Bike Sharing | CSV | Yes |
| [Restaurant review sentiment](examples/text_classification/README.md) | Train a PyTorch classifier with formed and compare word and word-pair features on Yelp reviews | JSON Lines | Yes |
| [Customer repurchase](examples/customer_repurchase/README.md) | Vary SQL aggregates and lookback windows on UCI Online Retail, then reuse the saved query for scoring | DuckDB | No |

Clone the repository once to get the examples and the template source.

```sh
git clone https://github.com/altescy/cookiecutter-ml-project.git
cd cookiecutter-ml-project
```

For a first experiment, run the bike demand comparison from the repository
root. The two runs use the same validation dates.

```sh
cd examples/bike_demand
uv sync --locked
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
uv run formed workflow run configs/experiments/history.jsonnet --step validation
uv run formed workflow run configs/experiments/moving_average.jsonnet
uv run mlflow ui --backend-store-uri "$MLFLOW_TRACKING_URI"
```

Compare the parent runs in the `bike_demand` experiment. Follow the
[bike demand guide](examples/bike_demand/README.md#export-and-evaluate)
to export a model and use its `runs:/` URI for evaluation and inference.
All three examples also accept registered MLflow versions and aliases.
Only text classification installs PyTorch. On Linux it uses CPU wheels.

## Develop the template

From the root of a local clone, install the locked dependencies and preview
your changes in a fresh sibling directory.

```sh
uv sync --locked
uv run cookiecutter . --output-dir ..
```

Use `make format` to format the template tooling. Run `make all` to check
the hooks, sync script and tests with Ruff and Pyright, verify example
consistency and run pytest.

The tests generate projects with and without the API, add a small task from
[test fixtures](tests/integration/fixtures/) and exercise training, model
restoration and inference. They also run the three standalone examples in
isolated environments with locked dependencies.

Use `TEMPLATE_PYTHON=3.15 make test` to select the test interpreter for
generated projects and examples. GitHub Actions tests Python 3.12 through 3.15.

### Keep the examples in sync

Run these commands at the repository root.

```sh
make check-examples
make sync-examples
make check-examples
```

`check-examples` renders fresh projects in a temporary directory and reports
missing or changed shared files. It also checks each lockfile with
`uv lock --check`. It leaves the example projects untouched.

`sync-examples` replaces shared files with the rendered versions and runs
`uv lock` in each example. Edit shared files in the Cookiecutter template
first. Review and commit the resulting example changes with the template.
The shared files are `.github/workflows/ci.yml`, `.gitignore`, `Makefile`,
`ruff.toml`, `pyrightconfig.json`, `pytest.ini`, the integration test for
dependency direction and the unit tests for prediction, batch orchestration
and the CLI. The following source modules also stay in sync.

- `domain/batch.py`
- `application/batch.py` and `application/prediction.py`
- `interface/cli/batch.py`
- `interface/web/app.py` and `interface/web/routes/health.py` for API-enabled
  projects, along with the readiness test

Each example owns the remaining sources, including settings, factories and
prediction routes. It also owns its task tests, data, README, formed settings,
Jsonnet, Python version and dependencies. The [sync script](scripts/sync_examples.py)
uses its `.python-version` when rendering CI.
