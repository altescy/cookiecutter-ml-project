{
  steps: {
    test: {
      type: 'project::test',
      model_uri: std.extVar('MODEL_URI'),
      names: ['mae', 'rmse'],
    },
  },
}
