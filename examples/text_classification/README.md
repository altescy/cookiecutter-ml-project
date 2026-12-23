# Restaurant review sentiment

Classify a short English review as `positive` or `negative`. This example
uses formed's PyTorch integration on CPU. It needs no pretrained model,
external dataset download or tracking server.

## Run the example

Run from this directory. See [the workflow](src/text_classification/interface/workflow/steps.py)
and [the PyTorch model package](src/text_classification/domain/model/).
Run only the validation branch while comparing candidates.

```sh
uv sync --locked
make all
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
uv run formed workflow run configs/experiments/words.jsonnet --step validation --execution-id words-1
uv run formed workflow run configs/experiments/bigrams.jsonnet --step validation --execution-id pairs-1
uv run formed workflow run configs/experiments/early_stopping.jsonnet --step validation --execution-id early-1
```

Compare the parent runs in the `text_classification` experiment with
`uv run mlflow ui --backend-store-uri "$MLFLOW_TRACKING_URI"`.

Formed versions registered functions. If you change feature behavior, bump
`FEATURE_VERSION` in `domain/features.py`. For changes to model behavior,
bump `MODEL_VERSION` in `domain/model/network.py`. These manual tags invalidate
cached steps and prevent loading incompatible artifacts. Use the training
code revision for artifacts missing version tags, label order or the
test ID digest. For a new dataset,
update the snapshot ID in `configs/experiments/words.libsonnet` and update
`SNAPSHOT` and `SOURCE_SHA256` in `infrastructure/dataset.py`. The loader verifies the
bundled file when it reads it.

Use fresh execution IDs when repeating these commands. Reference results
with seed 42 on CPU are shown below. Scores may vary with the runtime.

| Features | Validation accuracy | Validation macro F1 |
| --- | ---: | ---: |
| Single words | 0.73 | 0.729 |
| Single words and adjacent word pairs | 0.76 | 0.760 |
| Single words with early stopping | 0.75 | 0.749 |

The early stopping run checks validation loss after each epoch and restores
the best checkpoint after two epochs without improvement. It can train
for up to 30 epochs. It uses the training vocabulary for validation and
leaves the test rows untouched. Each fit uses a private temporary directory
for the early stopping checkpoint, including direct Python calls.
The [callbacks](src/text_classification/application/training/callbacks.py)
isolate the checkpoint path override required by the pinned formed version. Validation log loss was 0.493 in this run,
compared with 0.603 for the fixed eight-epoch word model. Lower is better.

To enable early stopping for the original eight-epoch budget, override
only the patience. The fit step always receives validation rows and uses
them for training decisions only when patience is set.

```sh
uv run formed workflow run configs/experiments/words.jsonnet --step validation \
  --overrides '{"steps.model.estimator.patience": 2}'
```

The bigram run adds pairs such as `not good` to the input vocabulary.
A difference of three correct predictions on 100 reviews is small.
Choose a candidate using validation results before evaluating the test split.

## Try the word model in Python

After `uv sync --locked`, run `uv run python` here. This fits the same
eight-epoch classifier without creating an experiment run.

```python
from text_classification.domain.data import split
from text_classification.application import evaluation
from text_classification.infrastructure import dataset
from text_classification.application.training.preprocessing import prepare
from text_classification.application.training.trainer import Estimator, fit

data = split(dataset.load(dataset.SNAPSHOT), seed=42, holdout_per_class=50)
params = Estimator(seed=42, embedding_dim=32, batch_size=32, learning_rate=0.01, epochs=8)
predictor = fit(prepare(data.train, ngrams=[1]), params)
print(evaluation.evaluate(predictor, data.validation))
```

## Export and evaluate

Run the complete graph for the selected candidate. The exporter saves
the trained network, vocabulary, n-gram sizes and output label order.
The export step prints `MODEL_URI=runs:/...`. Copy its value into the
export command below, replacing `<export-run-id>` with the **export
step's** run ID. Keep the same working directory and tracking URI.
The artifact is ready for use without registration.

```sh
uv run formed workflow run configs/experiments/bigrams.jsonnet --execution-id selected-1
export MODEL_URI='runs:/<export-run-id>/artifacts/predictor'
uv run formed workflow run configs/evaluate.jsonnet --execution-id heldout-1
uv run formed workflow run configs/evaluate_long.jsonnet --execution-id long-1
uv run python -m text_classification.interface.cli.batch examples/input.jsonl predictions.jsonl --batch-size 2
cat predictions.jsonl
uv run uvicorn text_classification.interface.web.app:create_app --factory
```

The reference run classified 75 of 100 test reviews correctly. The second
evaluation scores only test reviews with at least ten whitespace-separated
words, so the scores cover different populations. The [JSON Lines adapter](src/text_classification/infrastructure/batch.py)
expects one object per line with a string `request_id` and `text`.
It preserves the ID in the output and passes only the text to the model.
In another terminal, send the first review to the API using `text`.

```sh
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"The service was great, and the food was delicious."}'
```

Both interfaces return `sentiment`, `probabilities` and `model_uri`.
Each output line contains a nested JSON object for probabilities. Empty or whitespace-only
text is invalid. The final input line contains an unseen word. Unknown words
use the padding index and contribute nothing to the mean. A review with no
known words receives the class favored by the classifier bias.

Send an array of 1–128 observations to `POST /predict/batch` for ordered
predictions. Check `/health/live` and `/health/ready` with GET. Each worker
loads one predictor during startup. Run `uv run pytest tests/unit` for
isolated checks and `uv run pytest tests/integration` for complete workflows.

## How the task fits the workflow

- `domain/data.py` splits each label group and reserves
  50 rows per class for validation and another 50 for testing. Training uses
  the remaining 795 reviews.
- `domain/features.py` lowercases the text and extracts word n-grams. The
  `prepare` function in `application/training/preprocessing.py` builds the vocabulary from training
  rows alone. The data loader encodes each mini-batch in `Prepared.collate`.
  Validation and inference reuse the same indices.
- `Classifier` extends `formed.integrations.torch.BaseTorchModel`. It averages
  token embeddings and applies a linear layer. The [training adapter](src/text_classification/application/training/trainer.py)
  calls `TorchTrainer` with a shuffled `DataLoader`, a CPU distributor
  and `DefaultTorchTrainingEngine` using Adam and cross-entropy loss.
- The example defines a custom MLflow flavor named `sentiment`. It stores
  weights in Safetensors, the vocabulary in JSON and the architecture
  settings and ordered labels in MLflow metadata. Use the project loader with matching code
  to restore the model. Predictions use the saved order for both the class
  and its probabilities. Legacy artifacts use the original order of
  `negative`, then `positive`.
- `domain/metrics.py` calculates accuracy and the unweighted mean of F1
  across the two labels. Log loss uses the probabilities returned by the
  [prediction adapter](src/text_classification/domain/model/predictor.py).
- The split function checks for duplicate normalized reviews. Evaluation verifies
  the dataset digest and a digest of the ordered test IDs before selecting
  a subset. Older artifacts with explicit test IDs can still be evaluated.

To try a smaller embedding, save the following in
`configs/experiments/small.jsonnet`. Only the estimator changes, so formed
can reuse the vocabulary and prepared inputs.

```jsonnet
local train = import '../workflows/train.libsonnet';
local words = import 'words.libsonnet';

train(words { estimator+: { embedding_dim: 16 } })
```

```sh
uv run formed workflow run configs/experiments/small.jsonnet --step validation
```

Change `steps.dataset.seed` to resample the development split. Keep
`test_seed`, `holdout_per_class` and the snapshot fixed across candidates.
The reserved test IDs then stay the same. To vary only training randomness,
change `steps.model.estimator.seed` instead. The artifact records the split
parameters so evaluation can reconstruct the original test examples.

```sh
uv run formed workflow run configs/experiments/words.jsonnet \
  --overrides '{"steps.dataset.seed": 43}' --execution-id seed-43
```

## Use a saved model in Python

With `MODEL_URI` set, use the same [factory](src/text_classification/bootstrap/factory.py)
as batch and HTTP inference. It resolves the model URI once.
The application accepts the predictor directly.

```python
from text_classification.bootstrap.factory import build_container
from text_classification.bootstrap.settings import AppSettings
from text_classification.domain.data import Observation

container = build_container(AppSettings())
observation = Observation(text="The service was great, and the food was delicious.")
print(container.model_uri, container.predictor.predict([observation]))
```

To run the batch use case directly, use the batch factory as a context manager.

```python
from text_classification.application.batch import run_batch
from text_classification.bootstrap.factory import build_batch_container
from text_classification.bootstrap.settings import AppSettings

with build_batch_container(AppSettings(), "examples/input.jsonl", "predictions.jsonl") as job:
    run_batch(job.predictor, job.reader, job.writer, batch_size=2)
```

`JsonLinesBatchReader` uses the string request ID as the key.
`JsonLinesBatchWriter` writes that ID, the prediction and the pinned model URI.
The adapter replaces the destination only after a successful run.

To switch artifacts, call `build_container(AppSettings(model_uri=uri))`. Training uses formed step inputs and works
without `MODEL_URI`. Held-out evaluation reads its URI from the resolved
workflow, independently of the serving container.

## Optional registration

To register the selected artifact without retraining, run this while
`MODEL_URI` still points to the exported `runs:/` artifact.

```sh
uv run python - <<'PY'
import os
import mlflow

version = mlflow.register_model(os.environ["MODEL_URI"], "text_classification")
print(f"models:/text_classification/{version.version}")
PY
```

Set `MODEL_URI` to the printed URI for a specific version. If you assign
the alias `champion` in MLflow, you can instead set
`MODEL_URI=models:/text_classification@champion`. The batch job and API resolve
the alias once at startup and return the pinned URI. Restart the API
to pick up a changed alias. The held-out evaluation step logs
`resolved_model_uri` in its MLflow run.

## Data and attribution

Dimitrios Kotzias (2015), [Sentiment Labelled Sentences](https://doi.org/10.24432/C57604),
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See Kotzias, Denil, de Freitas and Smyth, *From Group to Individual Labels
Using Deep Features*, KDD 2015.

The bundled `src/text_classification/yelp_labelled.txt` is an adapted
copy of the Yelp subset under the same license. We normalized line endings,
trimmed surrounding whitespace and kept the first occurrence of each
lowercased word sequence, removing five duplicates from 1,000 sentences.
The tab-separated labels are 0 for negative and 1 for positive. The dataset
focuses on clearly positive and negative sentences. The model has no neutral
class. The inference examples are original inputs.
