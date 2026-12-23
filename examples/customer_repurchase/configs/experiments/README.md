# Change a feature without editing the trainer

Run these commands from the project root. Keep the cohort and label intervals
fixed so the scores describe the same prediction task.

## Change a parameter

```sh
uv run formed workflow run configs/experiments/extended.jsonnet --step validation \
    --overrides '{"steps.features.window_days":60}'
```

## Change the prediction target

To predict repurchase over 14 days, set the label horizon once.

```sh
uv run formed workflow run configs/experiments/extended.jsonnet --step validation \
    --overrides '{"steps.labels.horizon_days":14}'
```

The split step takes its horizon from the label step. The query uses
`$as_of` and `$end` as its inclusive start and exclusive end. Leave these
bounds in place. The default dates support up to 30 days across training,
validation and held-out evaluation. Move the dates together for a longer
horizon. Compare models only within the same target definition.

## Change the shape of the data

Copy [extended.sql](../sql/extended.sql) to `configs/sql/peak.sql` and add
`coalesce(max(r.amount), 0) AS peak_spend` to the SELECT list. Save this
configuration as `configs/experiments/peak.jsonnet`.

```jsonnet
local train = import '../workflows/train.libsonnet';
local base = import 'extended.libsonnet';
train(base { sql: importstr '../sql/peak.sql' })
```

```sh
uv run formed workflow run configs/experiments/peak.jsonnet --step validation
```

The reader keeps the customer ID out of the model and turns the other
columns into named numeric features. New columns require a new fit.
For the same schema with different semantics, e.g. average spend instead
of total spend, the SQL text still changes the cache key. Old artifacts
continue using the query that generated their training features.
