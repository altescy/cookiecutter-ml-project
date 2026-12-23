# {{ cookiecutter.project_name }}

Start in `src/{{ cookiecutter.__package_name }}/`. This scaffold has no dataset,
example model or predefined experiment. Use Python {{ cookiecutter.python_version }} and run
commands from this directory.

```sh
uv sync
make all
```

Commit `uv.lock` and add dependencies with `uv add`. The initial tests
check configuration and adapters without training a model.

For working implementations, see the template's
[examples](https://github.com/altescy/cookiecutter-ml-project/tree/main/examples)
and [architecture guide](https://github.com/altescy/cookiecutter-ml-project/blob/main/docs/architecture.md).

## Where to put code

| Package | What belongs here | May import |
| --- | --- | --- |
| `domain/` | Task data, features, predictors, metrics and batch contracts | Other domain modules |
| `application/` | Training, evaluation and batch prediction | Domain |
| `infrastructure/` | Reading snapshots, storing models and adapting batch I/O | Domain and application |
| `bootstrap/` | Runtime settings, dependency construction and storage | Domain for containers, infrastructure for factories |
| `interface/cli/` | Command-line entry points such as `batch.py` | Domain, application and bootstrap |
{% if cookiecutter.use_web_api == 'yes' %}| `interface/web/` | FastAPI application, dependencies and routes | Domain, application and bootstrap |
{% endif %}| `interface/workflow/` | formed step registrations in `steps.py` | Domain, application and infrastructure |

Pass data and predictors into application functions. Keep containers
at the serving entry points. Define task contracts in `domain/` and select
implementations in `bootstrap/factory.py`. Mirror each source package in `tests/unit/`. For example,
test `application/training.py` in `tests/unit/application/test_training.py`.
Put tests that cross boundaries in `tests/integration/`, including the
static dependency check. Run either group with `uv run pytest tests/unit`
or `uv run pytest tests/integration`.

## First experiment

1. Define `Observation`, `Target` and `Sample` in `domain/data.py`. An observation
   is one input to the predictor. It can contain measurements, text or
   aggregates computed upstream. Keep labels and record IDs separate.
   Define `Prediction` in `domain/model.py`.
2. Implement the readers in `infrastructure/dataset.py`. Define sample
   construction and split rules in `domain/data.py`. Reserve test rows
   for the selected candidate.
3. Implement `fit` in `application/training.py`. Return an object with
   `predict(observations)`. Put shared transforms in `domain/features.py`
   and keep fitted state in the predictor.
4. Define scores in `domain/metrics.py` and implement `evaluate` in
   `application/evaluation.py`. Try one fit and evaluation in a Python
   session or notebook before configuring a workflow.

### Choose the input to training

| Source | Reader output | Next step |
| --- | --- | --- |
| Separate labeled snapshots | `Sequence[Sample]` | Pass each split to training or evaluation |
| One event stream | Dated records | Build observations using only available history, then split |
| Upstream aggregates and labels | Rows keyed by ID and cutoff, separate targets | Join by key, check label windows and build samples |
| Partitioned data | Immutable partition references | Open partitions inside the training step |

The starter `load` function illustrates the first case. Change its arguments,
return type and registration together for other sources. Use typed functions
for independent reads so formed can reuse labels across feature experiments.

From the project root, the following notebook cell exercises the first case
after implementing the task. It needs no serving settings or tracking server.

```python
from {{ cookiecutter.__package_name }}.infrastructure import dataset
from {{ cookiecutter.__package_name }}.application import evaluation, training

train = dataset.load("training-v1")
valid = dataset.load("validation-v1")
predictor = training.fit(train)
scores = evaluation.evaluate(predictor, valid)
print(scores)
```

Use a `Sequence[Sample]` for training when you need indexing or multiple
passes. This can be a disk-backed dataset. For one-pass evaluation, consume
an `Iterable[Sample]` once. For example, pass a generator of
`(sample.target, sample.observation)` pairs to `predict_records` and
accumulate scores as the results arrive. Return one prediction per
observation in input order.

## Track an experiment

Adjust the step registrations in `interface/workflow/steps.py` if your signatures change.
Create a workflow in [configs/experiments](configs/experiments/README.md).
The following commands assume the file is named `baseline.jsonnet`.

```sh
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
uv run formed workflow visualize configs/experiments/baseline.jsonnet
uv run formed workflow run configs/experiments/baseline.jsonnet
uv run mlflow ui --backend-store-uri "$MLFLOW_TRACKING_URI"
```

`formed.yml` configures the MLflow organizer and local step cache.
Compare the validation metrics in MLflow. Keep credentials out of
workflow files. Use only trusted configs, caches and model artifacts.

## Save and load a predictor

Choose a storage format in `infrastructure/model.py`. Save the fitted state and the
feature definitions actually used by the predictor. Include the class
order for classification. Update formed step tags when changes to shared
helpers affect cached results. Store compatible versions with the model.
If the input comes from a configurable external transformation, save its
definition or immutable revision and parameters with the model. Load both
in the batch factory and pass the saved rules to the reader. Supply the
scoring date at runtime. Use the training snapshot for evaluation replay.

Keep persistence out of cacheable training steps. For example, add an uncached export step in
`interface/workflow/steps.py` and log the saved directory through formed's MLflow logger.
An MLflow flavor that logs directly also works. Registration is optional.

Implement `load_predictor(uri)` in `infrastructure/model.py` so it restores the same predictions
without loading training data. Test the round trip on a fixed set of
observations. Use a run artifact URI such as
`runs:/<export-run-id>/artifacts/predictor` or a registered model URI
such as `models:/{{ cookiecutter.project_slug }}/1`. Adjust the path to match your exporter.
If you support aliases, resolve each alias once before loading. Record
that exact version in predictions and evaluation runs.

## Inference

`AppSettings` reads `MODEL_URI` from the environment. Each job{% if cookiecutter.use_web_api == 'yes' %} or API instance{% endif %}
creates its own `Container` and loads one predictor. Training works without
`MODEL_URI`. Keep experiment parameters and workflow inputs in Jsonnet.

```sh
export MODEL_URI=models:/{{ cookiecutter.project_slug }}/1
uv run python -m {{ cookiecutter.__package_name }}.interface.cli.batch SOURCE DESTINATION --batch-size 128
{% if cookiecutter.use_web_api == 'yes' %}uv run uvicorn {{ cookiecutter.__package_name }}.interface.web.app:create_app --factory
{% endif %}```

To reuse the same setup in a Python session with `MODEL_URI` set, run

```python
from {{ cookiecutter.__package_name }}.bootstrap.factory import build_container
from {{ cookiecutter.__package_name }}.bootstrap.settings import AppSettings

container = build_container(AppSettings())
predictor = container.predictor
```

Use `AppSettings(model_uri=uri)` to select an artifact explicitly. Add
serving settings in `bootstrap/settings.py` and construct resources in
`bootstrap/factory.py`. Pass the predictor to `predict_batches` in
`application/prediction.py` to process an iterable in order.

### Batch input and output

The protocols in `domain/batch.py` describe two operations.

- `BatchReader.read()` yields `(key, observation)` pairs in input order.
- `BatchWriter.write(key, prediction)` receives one result with the original key.

Implement these operations and `open_batch` in `infrastructure/batch.py`.
The adapter interprets `SOURCE` and `DESTINATION` as files, tables or other
locations. Use a context manager to open the reader and writer, yield them
as a pair and close them after the job. Publish staged output on successful
exit and discard it on failure. Test an error after the first group.
For bulk destinations, buffer a bounded number of rows in the writer and
flush the final group before committing. Import batch-only clients inside
the batch factory to keep them out of other startup paths.

`build_batch_container` in `bootstrap/factory.py` selects the adapter and
provides a predictor, reader and writer for the job. The default key type
is `str`. To keep additional metadata, change the key type in the adapter
and the batch factory together. The model never sees the key.

```python
from {{ cookiecutter.__package_name }}.application.batch import run_batch
from {{ cookiecutter.__package_name }}.bootstrap.factory import build_batch_container
from {{ cookiecutter.__package_name }}.bootstrap.settings import AppSettings

with build_batch_container(AppSettings(), "SOURCE", "DESTINATION") as job:
    run_batch(job.predictor, job.reader, job.writer, batch_size=128)
```

`application/batch.py` controls the read, predict and write sequence.
`application/prediction.py` checks that each group has one prediction per
observation. To test the use case, pass a predictor and in-memory reader
and writer directly to `run_batch`.
{% if cookiecutter.use_web_api == 'yes' %}
### Serving HTTP requests

The factory in `interface/web/app.py` registers the routes. The lifespan
loads one predictor per worker before accepting requests and drops the
reference on shutdown. Close any external resources in its `finally` block.
Startup fails if the model cannot load. Use `GET /health/live` for liveness
and `GET /health/ready` for readiness. Restart workers to switch models.

Send one JSON observation to `POST /predict` or an array of 1–128 to
`POST /predict/batch`. Both use `Depends(get_predictor)` and synchronous
routes so compute runs outside the event loop. Map known input errors to
422 responses and keep internal exceptions private. Use `with TestClient(app)`
to run the lifespan in tests. Patch the loader to avoid real model downloads.
Override `get_predictor` via `app.dependency_overrides` to vary route behavior.

Measure latency, throughput and memory with realistic inputs. Each worker
loads a separate model. For CPU inference, tune worker and numerical library
thread counts together. For a GPU, start with one worker per device and
bound concurrent calls. Serialize access to non-thread-safe predictors.
Limit request bytes at the proxy and tune the item limit in
`interface/web/routes/prediction.py`. To combine independent requests,
use a queue with a size limit and a short timeout.
{% endif %}
