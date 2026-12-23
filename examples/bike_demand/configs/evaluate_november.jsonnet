local evaluate = import 'evaluate.jsonnet';
evaluate {
  steps+: {
    test+: {
      selection: { start: '2012-11-01', end: '2012-12-01' },
      names+: ['r2'],
    },
  },
}
