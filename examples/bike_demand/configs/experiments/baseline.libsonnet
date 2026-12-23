{
  data: import '../workflows/data.libsonnet',
  features: [{ type: 'lag', days: 7 }],
  estimator: { type: 'sklearn.linear_model:Ridge', alpha: 1.0 },
  metrics: ['mae', 'rmse'],
}
