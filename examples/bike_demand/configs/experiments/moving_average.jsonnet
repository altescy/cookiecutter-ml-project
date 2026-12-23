local base = import 'baseline.libsonnet';
local average = { type: 'rolling_mean', window: 7 };

{
  steps: {
    source: { type: 'project::load', snapshot: base.data.snapshot },
    dataset: base.data.split + {
      type: 'project::split',
      rows: { type: 'ref', ref: 'source' },
    },
    validation: {
      type: 'project::evaluate',
      model: { type: 'bike_demand.domain.model:Reference', feature: average },
      samples: { type: 'ref', ref: 'dataset.validation' },
      names: base.metrics,
    },
  },
}
