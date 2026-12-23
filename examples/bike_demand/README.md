# Next-day bike demand

Forecast tomorrow's Capital Bikeshare rentals at the end of each day.
The inputs are the forecast date and a sequence of completed daily counts,
oldest first. Training, batch and HTTP inference all derive the same features.

## Compare four experiments

Run from this directory. Start with [the features](src/bike_demand/domain/features.py),
[the model](src/bike_demand/domain/model.py) and [the formed steps](src/bike_demand/interface/workflow/steps.py).
Use the validation branch to compare candidates without saving model artifacts.

```sh
uv sync --locked
make all
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
uv run formed workflow run configs/experiments/baseline.jsonnet --step validation --execution-id base-1
uv run formed workflow run configs/experiments/moving_average.jsonnet --execution-id mean-1
uv run formed workflow run configs/experiments/history.jsonnet --step validation --execution-id hist-1
uv run formed workflow run configs/experiments/elastic_net.jsonnet --step validation --execution-id elastic-1
```

Formed versions registered functions. If you change feature behavior, bump
`FEATURE_VERSION` in `domain/features.py`. For changes to model behavior,
bump `MODEL_VERSION` in `domain/model.py`. These manual tags invalidate
cached steps and prevent loading incompatible artifacts. Use the training
code revision to serve a model without version tags or replay a split
without a test ID digest. For a new dataset,
update the snapshot ID in `configs/workflows/data.libsonnet` and update
`SNAPSHOT` and `SOURCE_SHA256` in `infrastructure/dataset.py`. The loader verifies the
bundled file when it reads it.

Use fresh execution IDs on subsequent runs or omit `--execution-id`.
Run `uv run mlflow ui --backend-store-uri "$MLFLOW_TRACKING_URI"` in
another terminal with the same working directory and environment.
Compare the parent runs in the `bike_demand` experiment.

| Experiment | Features | Validation MAE | Validation RMSE |
| --- | --- | ---: | ---: |
| Baseline Ridge | Count seven days earlier | 1,059.1 | 1,272.0 |
| Moving average | Use the previous seven-day mean directly | 700.0 | 922.7 |
| History Ridge | Baseline plus yesterday and the previous seven-day mean | 706.3 | 893.7 |
| Elastic Net | History plus 30-day mean, 30-day standard deviation and weekday | 717.5 | 883.9 |

All candidates use the same 92 validation dates. The three fitted models
also share 517 training dates. The moving average has the lowest MAE and
requires no training. Elastic Net has the lowest RMSE, which gives more
weight to larger errors. The commands below use History Ridge to show
how to export a fitted model that needs only seven days at prediction time.

## Try the baseline in Python

After `uv sync --locked`, run `uv run python` here. This fits the same
Ridge baseline without creating an experiment run.

```python
from sklearn.linear_model import Ridge
from bike_demand.domain.data import split
from bike_demand.infrastructure import dataset
from bike_demand.application import evaluation, training
from bike_demand.domain.features import Lag

rows = dataset.load(dataset.SNAPSHOT)
data = split(rows, 30, "2011-01-01", "2012-07-01", "2012-10-01", "2013-01-01")
predictor = training.fit(training.prepare(data.train, [Lag(7)]), Ridge(alpha=1.0))
print(evaluation.evaluate(predictor, data.validation, ["mae", "rmse"]))
```

## Change one thing at a time

`configs/experiments/history.libsonnet` adds features to the baseline.
The following example changes only the Ridge penalty. Save it as
`configs/experiments/alpha.jsonnet`:

```jsonnet
local train = import '../workflows/train.libsonnet';
local history = import 'history.libsonnet';

train(history {
  estimator+: { alpha: 5.0 },
})
```

```sh
uv run formed workflow run configs/experiments/alpha.jsonnet --step validation
```

The second fit can reuse the split, extracted training columns and scaler.
For a quick change to a single resolved step, use formed's `--overrides`.
This example fits a 30-day lag on the same dates as the seven-day
baseline. The exported predictor now requires 30 days at inference.

```sh
uv run formed workflow run configs/experiments/baseline.jsonnet \
  --overrides '{"steps.prepared.features.0.days": 30}' --execution-id lag30-1
```

For changes that affect multiple steps, edit the Jsonnet experiment.
For example, replace the penalty override in `alpha.jsonnet` with any
of the following, one at a time.

- `features+: [{ type: 'rolling_mean', window: 30 }]` adds a longer window.
- `estimator: { type: 'sklearn.linear_model:ElasticNet', alpha: 0.1, l1_ratio: 0.5 }` changes the estimator.
- `metrics+: ['r2']` adds a score using the same predictions.
- `data+: { split+: { train_start: '2011-07-01', validation_start: '2012-08-01' } }` changes the training period.

## Export and evaluate

Run the complete graph for the selected candidate. The exporter saves
the scaler and estimator as an MLflow scikit-learn model using skops.
The export step prints `MODEL_URI=runs:/...`. Copy its value into the
export command below, replacing `<export-run-id>` with the **export
step's** run ID. Keep the same working directory and tracking URI.
The artifact is ready for use without registration.

```sh
uv run formed workflow run configs/experiments/history.jsonnet --execution-id selected-1
export MODEL_URI='runs:/<export-run-id>/artifacts/predictor'
uv run formed workflow run configs/evaluate.jsonnet --execution-id test-1
uv run formed workflow run configs/evaluate_november.jsonnet --execution-id nov-1
```

The evaluation verifies the source and a digest of the ordered test dates
before filtering. November includes 30 of the 92 held-out days. Its MAE is
about 809 rentals per day, compared with about 942 for the full period.
The periods differ, so these scores describe different populations.
Older artifacts with explicit test dates can still be evaluated.

## Predict with raw history

```sh
uv run python -m bike_demand.interface.cli.batch examples/input.csv predictions.csv --batch-size 2
cat predictions.csv
uv run uvicorn bike_demand.interface.web.app:create_app --factory
```

The [CSV adapter](src/bike_demand/infrastructure/batch.py) retains the input `request_id` for joining results.
Send only the observation fields to the API. In another terminal, try the
first CSV observation as JSON.

```sh
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"date":"2012-12-29","history":[1749,1787,920,1013,441,2114,3095]}'
```

History Ridge predicts about 2,283 rentals. Both interfaces return
`expected_rentals` and `model_uri`. The CSV adapter decodes a quoted JSON
array in the `history` column. Send an array directly in the API request.
The supplied rows contain seven days each, enough for History Ridge.
Provide at least 30 days for the Elastic Net example. The caller is
responsible for providing consecutive counts ending the day before the
requested date. The loader checks dates in the training source.

Send an array of 1–128 observations to `POST /predict/batch` for ordered
predictions. Check `/health/live` and `/health/ready` with GET. Each worker
loads one predictor during startup. Run `uv run pytest tests/unit` for
isolated checks and `uv run pytest tests/integration` for complete workflows.

## Forecast boundaries

The shared split supplies 30 days of history to every candidate. For day *t*,
the seven-day experiments use *t−7* through *t−1*. Actual demand on *t*
can enter the forecast for the next day. This evaluates successive one-day
forecasts. Predicting a whole week at once would require a different procedure.

| Split | Forecast dates | Days |
| --- | --- | ---: |
| Training | 2011-01-31 through 2012-06-30 | 517 |
| Validation | 2012-07-01 through 2012-09-30 | 92 |
| Test | 2012-10-01 through 2012-12-31 | 92 |

The split settings in `configs/workflows/data.libsonnet` use inclusive starts
and an exclusive test end. New feature types belong in
`src/bike_demand/domain/features.py`. Give each dataclass a stable `kind` and add
it to `FEATURE_TYPES`. The workflow registers those names with Colt. The
model loader uses the same mapping without importing the workflow.
If a new feature needs more than 30 days, raise
`split.lookback` in the shared data configuration and rerun the candidates
on the new training dates. Changing a feature alone leaves the split intact.

## Use a saved model in Python

With `MODEL_URI` set, use the same [factory](src/bike_demand/bootstrap/factory.py)
as batch and HTTP inference. It resolves the model URI once.
The application accepts the predictor directly.

```python
from datetime import date

from bike_demand.bootstrap.factory import build_container
from bike_demand.bootstrap.settings import AppSettings
from bike_demand.domain.data import Observation

container = build_container(AppSettings())
observation = Observation(date=date(2012, 12, 29), history=(1749, 1787, 920, 1013, 441, 2114, 3095))
print(container.model_uri, container.predictor.predict([observation]))
```

To run the batch use case directly, use the batch factory as a context manager.

```python
from bike_demand.application.batch import run_batch
from bike_demand.bootstrap.factory import build_batch_container
from bike_demand.bootstrap.settings import AppSettings

with build_batch_container(AppSettings(), "examples/input.csv", "predictions.csv") as job:
    run_batch(job.predictor, job.reader, job.writer, batch_size=2)
```

`CsvBatchReader` carries the original row as the key. `CsvBatchWriter` merges
the prediction and pinned model URI into that row.
The adapter replaces the destination only after a successful run.

To switch artifacts, call `build_container(AppSettings(model_uri=uri))`. Training uses formed step inputs and works
without `MODEL_URI`. Held-out evaluation reads its URI from the resolved
workflow, independently of the serving container.

## Optional registration

To register the selected artifact without retraining, run this while
`MODEL_URI` still points to the exported `runs:/` artifact.

```sh
uv run python - <<'PY'
import os
import mlflow

version = mlflow.register_model(os.environ["MODEL_URI"], "bike_demand")
print(f"models:/bike_demand/{version.version}")
PY
```

Set `MODEL_URI` to the printed URI for a specific version. If you assign
the alias `champion` in MLflow, you can instead set
`MODEL_URI=models:/bike_demand@champion`. The batch job and API resolve
the alias once at startup and return the pinned URI. Restart the API
to pick up a changed alias. The held-out evaluation step logs
`resolved_model_uri` in its MLflow run.

## Data and attribution

Hadi Fanaee-T (2013), [Bike Sharing](https://doi.org/10.24432/C5W894),
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The bundled `src/bike_demand/daily.csv` keeps all 731 rows of `day.csv`,
retaining only `dteday` and `cnt` as `date` and `rentals`. The sample input
contains the observed histories for December 29–31, 2012. Both CSV files
are provided under the same license. No dataset download is required.
