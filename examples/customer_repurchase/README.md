# Customer repurchase from warehouse aggregates

Predict whether a customer who ordered in the last 90 days will buy again in
the next 30 days. DuckDB plays the role of a warehouse. It scans a bundled
Parquet snapshot and returns **one aggregate row per eligible customer**.
No external account, networked database or HTTP service is required.

## Compare feature definitions

Run the commands from this directory with uv and Python 3.12 through 3.15.
The local `.python-version` selects 3.12 by default.

```sh
uv sync --locked
make all
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
for experiment in baseline extended long_window random_forest; do
    uv run formed workflow run "configs/experiments/$experiment.jsonnet" --step validation
done
```

The training cutoff is 2011-08-01. All four candidates use the same 1,923
validation customers on 2011-09-01. Both scores measure probability error.
Lower values are better. The Brier score is the mean squared error between
the predicted probability and the binary outcome.

| Experiment | Aggregate columns | Window | Classifier | Brier | Log loss |
| --- | --- | ---: | --- | ---: | ---: |
| [baseline](configs/experiments/baseline.jsonnet) | Orders and spend | 30 days | Logistic regression | 0.2252 | 0.6437 |
| [extended](configs/experiments/extended.jsonnet) | Also active days, units and recency | 30 days | Logistic regression | 0.2225 | 0.6373 |
| [long_window](configs/experiments/long_window.jsonnet) | Extended | 90 days | Logistic regression | 0.2053 | 0.5989 |
| [random_forest](configs/experiments/random_forest.jsonnet) | Extended | 90 days | Random forest | 0.2074 | 0.6080 |

These are reference results for a single historical split. Compare the parent
runs in MLflow with `uv run mlflow ui --backend-store-uri "$MLFLOW_TRACKING_URI"`.

## Try the same task in a notebook

Run this cell from the project root. The feature and label queries
use the same split rules as the workflow. The feature window and
label horizon are separate parameters.

```python
from pathlib import Path

from customer_repurchase.application import evaluation, training
from customer_repurchase.domain.data import split
from customer_repurchase.infrastructure import dataset

sql = Path("configs/sql")
dates = ["2011-08-01", "2011-09-01"]
query = (sql / "cohort.sql").read_text() + "\n" + (sql / "extended.sql").read_text()
features = dataset.extract(query, window_days=90, dates=dates)
labels = dataset.labels((sql / "labels.sql").read_text(), dates, horizon_days=30)
data = split(features.rows, labels.positives, labels.horizon_days)
predictor = training.fit(data.train, estimator="logistic")
print(evaluation.evaluate(predictor, data.validation))
```

## Save the selected model and score a later date

Run the selected workflow without `--step` to export a model. Use the
`MODEL_URI=runs:/...` value printed by the export step in the same shell.

```sh
uv run formed workflow run configs/experiments/long_window.jsonnet
export MODEL_URI='runs:/<export-run-id>/artifacts/predictor'
uv run formed workflow run configs/evaluate.jsonnet
uv run python -m customer_repurchase.interface.cli.batch 2011-12-01 predictions.duckdb --batch-size 128
```

The held-out run uses 2011-10-01 and 2,151 customers. The reference Brier
score is 0.2062 and log loss is 0.6061. The CLI uses 2011-12-01 for inference
without future labels. It writes 2,840 rows to the `predictions` table.
Use a dedicated output database. A successful job replaces that table.
A failed or empty job leaves the previous table intact.

```sh
uv run python - <<'PY'
import duckdb

with duckdb.connect("predictions.duckdb", read_only=True) as db:
    db.sql("SELECT * FROM predictions ORDER BY probability DESC, customer_id LIMIT 5").show()
PY
```

## What changes when a query changes?

1. [The cohort query](configs/sql/cohort.sql) selects customers with an order
   in `[as_of - 90 days, as_of)`. A left join keeps customers with no orders
   in the shorter feature window. Counts and totals default to zero. Recency
   defaults to 91 days. [Labels](configs/sql/labels.sql) use a separate query
   for `[as_of, as_of + 30 days)`. The cutoff day belongs to the label.
   Change `steps.labels.horizon_days` to change the prediction target.
   The same horizon controls query bounds, split checks and replay.
   Keep all cutoffs at least one horizon apart and allow time for labels
   to mature before the end of the snapshot.
2. [The workflow](configs/workflows/train.libsonnet) uses Jsonnet `importstr`
   to pass the actual SQL and a separate window parameter to formed. Editing
   a query in place changes its cache key. The label step is reusable across
   feature experiments. Changing only the estimator reuses the aggregates
   and the split. Update step tags if imported extraction helpers change.
3. [The reader](src/customer_repurchase/infrastructure/dataset.py) binds dates in
   DuckDB. Each query returns a unique, ascending integer `customer_id` followed
   by named, finite numeric columns. IDs travel as string keys outside the
   model. [Observation](src/customer_repurchase/domain/data.py) holds the returned
   values by name. [The input matrix](src/customer_repurchase/domain/features.py)
   enforces the training schema and restores its column order.
4. [The exporter](src/customer_repurchase/infrastructure/model.py) saves the fitted
   pipeline with its column order, feature SQL and digest, window, label SQL,
   label horizon, cutoff dates and snapshot digest in MLflow. Evaluation and batch scoring
   read the saved definition even after local SQL changes. Use trusted
   artifacts. The stored query will execute in DuckDB. A registry alias is
   resolved once to a numbered version for each evaluation or batch job.
5. [The batch factory](src/customer_repurchase/bootstrap/factory.py) supplies the
   saved query to the reader. The standard batch use case receives an ordinary
   predictor, reader and writer. The output adapter commits once after the
   stream finishes.

To try a different aggregate or window, see [the experiment guide](configs/experiments/README.md).

## Moving to a remote warehouse

Replace the Parquet view and result cursor in the data adapter and the output
transaction in the batch adapter. Keep credentials in runtime settings.
Use the warehouse's immutable snapshot ID as an explicit step input. Keep
the prediction date separate from the saved aggregation rules. A production
source with late arrivals also needs an availability cutoff.

This small example materializes the aggregate training and validation sets
in memory. Batch scoring reads up to 512 rows at a time and writes one
record at a time. For large jobs, stage bulk inserts or use a warehouse
load job. For larger training sets, pass snapshot or table references
between steps and read partitions in the trainer.

## Data and attribution

[Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) by
Daqing Chen (2015), UCI Machine Learning Repository,
[doi:10.24432/C5BW33](https://doi.org/10.24432/C5BW33), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The bundled [orders.parquet](src/customer_repurchase/orders.parquet) is an
adaptation of the original workbook. The offline preparation kept positive
quantities and prices with known customer IDs, excluded cancellation invoices,
and grouped lines by customer, calendar date and invoice. It retained the
customer ID, date, gross amount in pounds and total units. The resulting
18,532 orders cover 4,338 customers. Returns are excluded, so spend is
gross purchase value. The final partial day, 2011-12-09, is excluded from
feature and label windows. The snapshot is ready to use.
