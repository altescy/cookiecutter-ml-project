local train = import '../workflows/train.libsonnet';
local history = import 'history.libsonnet';

train(history {
  features+: [
    { type: 'rolling_mean', window: 30 },
    { type: 'rolling_std', window: 30 },
    { type: 'day_of_week' },
  ],
  estimator: { type: 'sklearn.linear_model:ElasticNet', alpha: 0.1, l1_ratio: 0.5 },
  metrics+: ['r2'],
})
