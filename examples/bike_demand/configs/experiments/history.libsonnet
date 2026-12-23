local base = import 'baseline.libsonnet';
base {
  features+: [
    { type: 'lag', days: 1 },
    { type: 'rolling_mean', window: 7 },
  ],
}
