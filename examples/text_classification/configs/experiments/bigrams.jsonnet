local train = import '../workflows/train.libsonnet';
local words = import 'words.libsonnet';

train(words {
  ngrams+: [2],
})
