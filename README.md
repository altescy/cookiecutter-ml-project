# Cookiecutter ML Project

Start a Python ML project with [formed](https://github.com/altescy/formed),
Jsonnet and [MLflow](https://mlflow.org/). The generated scaffold contains
no example data, feature definitions, estimators or training experiments.
You provide the task implementation. An optional FastAPI entry point and
the batch command share the same prediction interface.

## Generate a project

Install [uv](https://docs.astral.sh/uv/) and Make, then run from this checkout:

```sh
uvx cookiecutter . --output-dir ../
```

To accept the defaults and check the empty scaffold:

```sh
uvx cookiecutter . --no-input --output-dir ../
cd ../my_ml_project
uv sync
make all
uv run python -m my_ml_project.interface.cli.batch --help
```

Commit the generated `uv.lock`. Begin with the generated README and
`src/<package>/domain/data.py`. Define the observation, dataset, features,
model and metrics. Try a fit and evaluation in Python before adding a Jsonnet
entry point in `configs/experiments/`.
Training and inference require your implementation. The initial checks
exercise the interfaces without training a model.

| Option | Default | Purpose |
| --- | --- | --- |
| `project_name` | My ML Project | Display name |
| `project_slug` | Derived from the name | Directory, distribution and MLflow experiment. Hyphens become underscores in the Python package. |
| `python_version` | 3.13 | Choose 3.12, 3.13 or 3.14. |
| `use_web_api` | no | Choose `yes` to generate `interface/web/`, API tests and direct dependencies for FastAPI, Uvicorn and the test client. |

Keep Cookiecutter hooks enabled. With `use_web_api=no`, the generation hooks
omit the web package and its unit and integration tests. If you regenerate
over an existing web package, generation stops before deleting any user files.
Use a fresh destination. Disabling hooks skips both validation and cleanup.
MLflow may still install FastAPI and Uvicorn as transitive dependencies.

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

[Next-day bike demand](examples/bike_demand/README.md) implements the task
interfaces with an attributed extract of UCI Bike Sharing. It demonstrates
time-based splits, feature selection, a moving average, Ridge and Elastic Net.

```sh
cd examples/bike_demand
uv sync --locked
make all
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
uv run formed workflow run configs/experiments/history.jsonnet --step validation
uv run formed workflow run configs/experiments/moving_average.jsonnet
```

[Restaurant review sentiment](examples/text_classification/README.md)
uses formed's PyTorch integration and the Yelp subset of UCI Sentiment
Labelled Sentences. It compares words and word pairs, learns a vocabulary
on the training split and restores the vocabulary, weights and label order for inference.

```sh
cd examples/text_classification
uv sync --locked
make all
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
uv run formed workflow run configs/experiments/words.jsonnet --step validation
uv run formed workflow run configs/experiments/bigrams.jsonnet --step validation
```

[Customer repurchase](examples/customer_repurchase/README.md) uses DuckDB
to aggregate UCI Online Retail orders before the data reaches Python. Compare
SQL definitions, lookback windows and classifiers on the same customers.
The saved model supplies the query for later batch jobs. This example uses
`use_web_api=no` and includes its own snapshot.

```sh
cd examples/customer_repurchase
uv sync --locked
make all
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
uv run formed workflow run configs/experiments/extended.jsonnet --step validation
uv run formed workflow run configs/experiments/long_window.jsonnet --step validation
```

Compare the resulting parent runs with
`uv run mlflow ui --backend-store-uri "$MLFLOW_TRACKING_URI"`.
The example READMEs show how to run the full workflow to save an artifact,
evaluate it with `MODEL_URI` and run batch inference. All three use the
same application code for bounded prediction with different adapters for
CSV, JSON Lines and DuckDB. Use the printed `runs:/` URI directly.
All three examples support registered MLflow versions and resolve aliases
before recording predictions. Bike demand and text classification also
demonstrate HTTP serving.

Run each block from the repository root. Each directory is a complete
project with its own lockfile, tests and CI workflow. You can also copy
any example directory to a separate checkout. Only the classification example
adds PyTorch. On Linux it selects CPU wheels from the PyTorch index.

## Keep the examples in sync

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

## Develop the template

```sh
uv sync --locked
make format
make all
```

Ruff and Pyright check the hooks, sync script and template tests.
`make all` also runs the consistency check and pytest. Tests render projects
with and without the API, exercise sync in a temporary checkout and run all three
standalone examples with their locked dependencies in isolated environments.
Both generated projects receive a tiny task from [test fixtures](tests/integration/fixtures/).
The tests run the Python quickstart and workflow, restore the saved predictor and check
batch output. The API-enabled test also checks MLflow metrics and compares
single and batched HTTP predictions with CLI output. The fixtures are never included in generated projects.
Use `TEMPLATE_PYTHON=3.12 make test` to select the test interpreter for
generated projects and examples. GitHub Actions tests Python 3.12, 3.13
and 3.14.

See [Architecture](docs/architecture.md) for the workflow and extension points.
