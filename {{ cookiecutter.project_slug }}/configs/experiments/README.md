# Experiments

Put Jsonnet workflows here. For example, if `dataset.load` accepts separate
immutable training and validation snapshot IDs, save this as `baseline.jsonnet`
and replace the two IDs.

```jsonnet
local ref(name) = { type: 'ref', ref: name };
{
  steps: {
    train: { type: 'project::load', snapshot: 'training-v1' },
    valid: { type: 'project::load', snapshot: 'validation-v1' },
    model: { type: 'project::fit', samples: ref('train') },
    validation: { type: 'project::evaluate', model: ref('model'), samples: ref('valid') },
  },
}
```

If your data comes from one source, define split rules in `domain/data.py`, register the function in
`interface/workflow/steps.py` and reference its outputs. Add typed arguments to
your functions and supply them directly on the corresponding step.

For independent sources, register separate steps for observations and
targets. Pass the snapshot ID, transformation content or immutable revision,
cutoff and parameters to the step that uses them. Editing a file in place
will not change its path. Read its content into Jsonnet with `importstr`
when it determines the result. Keep data reads inside step functions.
For large inputs, cache immutable references and open them during training.

Cache only deterministic steps with inputs that identify their contents.
By default, formed uses the registered function's source for its version.
An explicit `version` replaces this behavior. When an imported helper or
dependency changes, update a step tag such as `tags=["features-v2"]` or
bump a manually managed version. Use `cacheable=False` for side effects
such as saving a model. Use `deterministic=False` for unseeded fits.
