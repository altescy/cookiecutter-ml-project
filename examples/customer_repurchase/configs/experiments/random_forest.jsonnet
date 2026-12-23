local train = import '../workflows/train.libsonnet';
local config = import 'extended.libsonnet';
train(config { window_days: 90, estimator: 'forest' })
