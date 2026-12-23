{
  data: {
    snapshot: 'uci-yelp-v1',
    split: { test_seed: 42, seed: 42, holdout_per_class: 50 },
  },
  ngrams: [1],
  estimator: {
    type: 'text_classification.application.training.trainer:Estimator',
    seed: 42,
    embedding_dim: 32,
    batch_size: 32,
    learning_rate: 0.01,
    epochs: 8,
  },
}
