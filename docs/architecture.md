# Architecture

The template uses a hexagonal architecture. Domain rules and application
functions can run in a Python session with no tracking server or workflow.
Serving entry points use factories to assemble dependencies. Formed wires
experiments through step references. Application functions receive only the
data, predictors and I/O operations they use.

## Where to make a change

| File under `src/<package>/` | Responsibility |
| --- | --- |
| `domain/data.py` | Observations, targets, labeled samples and split rules |
| `domain/batch.py` | Reader and writer protocols and the association between keys and predictions |
| `domain/features.py` | Transformations shared by training and inference |
| `domain/model.py` | Prediction fields, the predictor protocol and model behavior |
| `domain/metrics.py` | Scoring rules on targets and predictions |
| `application/batch.py` | Read observations, request predictions and write keyed results |
| `application/training.py` | Build fitted state from training data and fit the model |
| `application/evaluation.py` | Select examples, predict and compute scores |
| `application/prediction.py` | Predict in order over an iterable in bounded batches |
| `infrastructure/dataset.py` | Read and verify a data snapshot |
| `infrastructure/model.py` | Save and restore a fitted predictor |
| `infrastructure/batch.py` | Open batch resources, parse records and persist predictions |
| `bootstrap/settings.py` | Validate serving configuration from the environment or explicit arguments |
| `bootstrap/container.py` | Hold dependencies using domain types |
| `bootstrap/factory.py` | Select adapters and construct dependencies from settings |
| `interface/workflow/steps.py` | Register formed steps, connect adapters and report results |
| `interface/cli/batch.py` | Pass CLI arguments and configured resources to `run_batch` |
| `interface/web/app.py` | Manage startup and shutdown when HTTP serving is enabled |
| `interface/web/dependencies.py` | Provide the worker's predictor through FastAPI dependencies |
| `interface/web/routes/` | Validate requests and expose prediction and health endpoints |

### Dependency direction

- Domain code imports only other domain modules within the project.
  A task may use a modeling library directly.
- Application functions use domain types and can call one another.
- Infrastructure can depend on domain and application code.
- Within bootstrap, containers import only domain types from the project.
  Factories import settings, containers and infrastructure implementations.
  Neither module depends on entry points.
- Group entry points by how users invoke them. CLI commands and HTTP routes
  get dependencies from bootstrap. Only `interface/workflow/` imports
  infrastructure directly. This keeps formed independent of serving settings.

`tests/integration/test_architecture.py` checks static Python imports across these
boundaries. It does not inspect dynamic imports or Jsonnet references.
Exercise those in workflow tests. Mirror each package under `tests/unit/`
and exercise complete flows in `tests/integration/`.

### Configuration and lifetime

| Input | Owner | Lifetime |
| --- | --- | --- |
| `MODEL_URI` for inference | `AppSettings` and `build_container` | One batch invocation or API instance |
| Snapshot, feature choices, estimator and split settings | Jsonnet and formed step inputs | One experiment |
| Model URI for held-out evaluation | Explicit step argument from Jsonnet or an override | One evaluation |
| Cache and organizer | `formed.yml` | Workflow execution |
| Tracking and registry endpoints | MLflow environment variables | MLflow client configuration |

Create settings after parsing CLI arguments or in the API lifespan.
`build_container(settings)` loads the predictor eagerly. All three examples
resolve registry aliases before loading. Batch writers receive the pinned
URI. The web examples also store it alongside the predictor in the container.
A missing artifact fails startup. In a Python session, call
`build_container(AppSettings(model_uri=uri))` to switch models.

`build_batch_container` opens the reader and writer for the duration of
a batch job. It reuses the same model setup and passes the pinned URI to
the output adapter. API workers only need the predictor and its metadata.
Both containers are frozen dataclasses. Application functions accept the
individual dependencies they need, so tests can supply in-memory objects
directly.

Keep state that affects training visible to formed. The evaluation workflows
take `MODEL_URI` as the default for `steps.test.model_uri` and log the URI
they actually evaluated. An explicit override can therefore evaluate a
different model from the one selected for serving.

### Adding a capability

Start with ordinary functions. Pass loaded samples into `fit` and pass a
predictor into `evaluate`. A predictor returns one prediction per observation,
in order. Structural typing allows a fitted network and a moving average
to satisfy the same protocol. The runtime check supports formed step references.

For a new snapshot source, implement the reader in `infrastructure` and
connect it in `interface/workflow/steps.py`. Keep registration free of data
access so importing a workflow or inspecting a graph needs no dataset.
Check the snapshot on actual reads and include its immutable identity in
the cache key. A cache hit can skip the reader entirely.

Keep sample construction and time boundaries in `domain/data.py`.
Use `application/evaluation.py` for evaluation subsets and scoring.
The same functions can then run from a notebook and a formed step.
The workflow selects adapters and reports results through the organizer.

Register additional step modules in `formed.yml` under `required_modules`. Put a new command beside
`interface/cli/batch.py` and keep the use case in `application/`.
For a new task-specific capability, define its contract in `domain`,
implement it in `infrastructure`
and use the contract in `application`. Select implementations in
`bootstrap/factory.py` and close resources when the job or API lifespan ends.

Grow a module into a package when it has multiple responsibilities.
[Bike demand](../examples/bike_demand/src/bike_demand/) keeps a single
[training module](../examples/bike_demand/src/bike_demand/application/training.py).
[Text classification](../examples/text_classification/src/text_classification/)
separates [preparation and training](../examples/text_classification/src/text_classification/application/training/)
from [the network and predictor](../examples/text_classification/src/text_classification/domain/model/).
Inference can import the predictor without importing the training loop.

### When the source computes features

Define `Observation` at the point where Python receives one prediction input.
In [customer repurchase](../examples/customer_repurchase/README.md) that input
is a customer's named aggregates at a given date. Order lines stay in the
warehouse. The customer ID travels separately as the batch key.

The [workflow](../examples/customer_repurchase/configs/workflows/train.libsonnet)
passes the transformation itself (SQL via Jsonnet `importstr`) and its window
to the extraction step. The step also carries the snapshot digest as a tag.
This lets formed distinguish edits at the same path and reuse the extraction
when only the estimator changes. The label step is independent.

The [adapter](../examples/customer_repurchase/src/customer_repurchase/infrastructure/dataset.py)
executes the query. MLflow stores the query, window and column order with the
model. The [batch factory](../examples/customer_repurchase/src/customer_repurchase/bootstrap/factory.py)
loads both together and gives the saved rules and a new date to the reader.
The predictor checks the column names and restores training order.

The split and export steps both use the horizon from the label step. The [domain rules](../examples/customer_repurchase/src/customer_repurchase/domain/data.py)
compute the exclusive end date for label queries, snapshot completeness
and split checks. A later test run uses the saved horizon, even if the
training configuration has changed.

SQL stays local to this example. A different source could identify a
transformation by an immutable service revision and its parameters.

## Reproducible experiments

Use formed for execution and caching and its MLflow organizer for tracking.
Keep parameters on the step that consumes them. Fit transformations on
training rows alone. Compare candidates on the same validation examples.
Reserve the test split for the selected model. Make evaluation and export
uncached so they report results even when training is cached.

All three examples verify a local snapshot. The first step caching
project data classes uses their module path as a tag. Moving those classes
then invalidates cached objects that would require the old imports.
In bike demand and text classification, export uses the fitted
predictor and actual split parameters, including formed overrides. A digest
of ordered test IDs guards replay before filtering. In all three examples,
the evaluation step logs the pinned `resolved_model_uri` in MLflow even when its input is an alias.

Formed versions the registered function. For changes to imported code,
bump the relevant version in the same change. Bike demand and text classification pass
`FEATURE_VERSION` to preparation and `MODEL_VERSION` to fitting as step tags.
They record both values in the artifact and check them on load. A version
change invalidates cached results for dependent steps. A missed bump can
reuse stale state. Keep the code revision, lockfile and snapshot for each
release. For older artifacts missing version tags, class order or split
digests, use the revision that produced them or retrain before upgrading.

## Entry points

Use `python -m <package>.interface.cli.batch SOURCE DESTINATION`. The CLI passes
opaque locations to the batch factory. The application calls `reader.read()`
once and passes the stream to `predict_records`. The predictor receives only
observations. For each result the application calls `writer.write(key, prediction)`
in order. The key travels alongside its observation, so repeated keys work too.

The [bike demand adapter](../examples/bike_demand/src/bike_demand/infrastructure/batch.py)
uses the original CSV row as its key to preserve extra columns. The
[text classification adapter](../examples/text_classification/src/text_classification/infrastructure/batch.py)
uses a string request ID. Both publish a temporary file only after processing
succeeds. Exceptions propagate through the factory context so the adapter
can discard partial output. The
[repurchase adapter](../examples/customer_repurchase/src/customer_repurchase/infrastructure/batch.py)
uses the prediction date as the source and a DuckDB file as the destination.
It commits the replacement table at the same boundary, rolling back on failure.

Training consumes a reusable sequence. The examples keep their small data
splits in memory. Text classification encodes only the current mini-batch
with the training vocabulary. For larger datasets, consider a disk-backed
sequence or pass an immutable snapshot reference between formed steps.
Avoid caching open handles or one-shot iterators. Evaluation consumes an
iterable once and updates metrics without collecting the predictions.

For data larger than memory, have the extraction step publish immutable
partitions and return a manifest URI. Include the source revision and
transformation parameters as step inputs. Open partitions inside the trainer
and fit preprocessing only on training partitions. Use a streaming reader
for scoring and buffer inserts inside the writer. Flush the last group
before publishing. Prediction batch size and write buffer size can differ.

For HTTP, choose `use_web_api=yes` and run
`uv run uvicorn <package>.interface.web.app:create_app --factory`.
A worker loads one predictor during startup. The single and batch endpoints
use the same dependency. A batch request contains 1–128 observations.
Requests can overlap, so verify that the predictor supports concurrent use.
Budget memory per worker and measure tail latency before increasing concurrency.

Set `MODEL_URI` to the exported `runs:/` URI or a registered version or alias.
Resolve an alias once per job or API instance and include the pinned URI in
predictions. Keep batch-only imports inside `build_batch_container` so an
API worker can start without importing batch adapters.
