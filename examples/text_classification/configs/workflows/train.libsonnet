local ref(name) = { type: 'ref', ref: name };

function(config)
{
  steps: {
    source: { type: 'project::load', snapshot: config.data.snapshot },
    dataset: config.data.split + { type: 'project::split', rows: ref('source') },
    prepared: { type: 'project::prepare', samples: ref('dataset.train'), ngrams: config.ngrams },
    model: {
      type: 'project::fit',
      prepared: ref('prepared'),
      estimator: config.estimator,
      validation: ref('dataset.validation'),
    },
    validation: {
      type: 'project::evaluate',
      model: ref('model'),
      samples: ref('dataset.validation'),
    },
    export: {
      type: 'project::export',
      model: ref('model'),
      data: ref('dataset'),
    },
  },
}
