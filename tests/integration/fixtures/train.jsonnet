local base = import 'baseline.jsonnet';
base {
  steps+: {
    export: { type: 'project::export', predictor: { type: 'ref', ref: 'model' } },
  },
}
