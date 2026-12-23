local ref(name) = { type: 'ref', ref: name };
local dates = ['2011-08-01', '2011-09-01'];

function(config)
{
  steps: {
    features: {
      type: 'project::features',
      dates: dates,
      sql: (importstr '../sql/cohort.sql') + '\n' + config.sql,
      window_days: config.window_days,
    },
    labels: {
      type: 'project::labels',
      dates: dates,
      sql: importstr '../sql/labels.sql',
      horizon_days: 30,
    },
    dataset: {
      type: 'project::split',
      rows: ref('features.rows'),
      positives: ref('labels.positives'),
      horizon_days: ref('labels.horizon_days'),
    },
    model: { type: 'project::fit', samples: ref('dataset.train'), estimator: config.estimator },
    validation: { type: 'project::evaluate', model: ref('model'), samples: ref('dataset.validation') },
    export: { type: 'project::export', model: ref('model'), features: ref('features'), labels: ref('labels') },
  },
}
