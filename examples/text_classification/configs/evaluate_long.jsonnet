local evaluate = import 'evaluate.jsonnet';
evaluate {
  steps+: {
    test+: { selection: { min_words: 10 } },
  },
}
