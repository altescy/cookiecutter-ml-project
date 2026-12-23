{
  steps: {
    test: {
      type: 'project::test',
      model_uri: std.extVar('MODEL_URI'),
      as_of: '2011-10-01',
    },
  },
}
