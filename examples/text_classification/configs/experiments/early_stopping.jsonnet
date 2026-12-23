local train = import '../workflows/train.libsonnet';
local words = import 'words.libsonnet';

train(words {
  estimator+: { epochs: 30, patience: 2 },
})
