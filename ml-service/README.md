
# Machine Learning Service

Python service responsible for Machine Learning preprocessing
and inference capabilities.

## Requirements

- Python 3.14
- uv
- TensorFlow (installed by `uv sync`)

## Setup

Install project dependencies:

```powershell
uv sync
```

## Run locally

Start the FastAPI application:

```powershell
uv run uvicorn ml_service.main:app --reload --host 127.0.0.1 --port 8000
```

The EDA runner uses `data/raw/machine_telemetry_100_machines_30_days.csv`
by default. Override its location with the `DATASET_PATH` environment variable.

## Preparing data for Logistic Regression

The preprocessing step splits records by a global timestamp boundary, scales
numeric sensor features using training data only, and returns class weights
calculated from the training target. It purges a 24-hour gap before the test
window to reduce overlap with `MachineFailureNext24h` label horizons:

```python
from ml_service.config import get_settings
from ml_service.datasets.loader import load_dataset
from ml_service.preprocessing import prepare_dataset

dataset = load_dataset(get_settings().dataset_path)
prepared = prepare_dataset(dataset)
```

Use `prepared.class_weight` when constructing the Logistic Regression model.
The label-generation script is not included in this repository; confirm the
24-hour horizon against its source if that logic changes.

Train, predict, and save the fitted model together with its preprocessor:

```python
from ml_service.models.logistic_regression import predict_logistic_regression
from ml_service.training import (
    save_logistic_regression_artifact,
    train_logistic_regression,
)

artifact = train_logistic_regression(
    prepared.X_train,
    prepared.y_train,
    preprocessor=prepared.preprocessor,
    class_weight=prepared.class_weight,
)
predictions = predict_logistic_regression(artifact.model, prepared.X_test)
save_logistic_regression_artifact(artifact)
```

`predictions.failure_probabilities` contains the probability for class `1`.

## Training the MLP

The MLP is implemented with TensorFlow/Keras. It uses the most recent pre-test
time window for validation, keeps the final test window separate, applies
training-derived class weights, and stops when validation log loss no longer
improves. Its saved `.zip` bundle includes the TensorFlow model, fitted scaler,
and best validation checkpoint:

```python
from ml_service.models.neural_network import predict_mlp_classifier
from ml_service.training import save_mlp_artifact, train_mlp_classifier

prepared_for_mlp = prepare_dataset(dataset, validation_size=0.2)
mlp_artifact = train_mlp_classifier(prepared_for_mlp)
mlp_predictions = predict_mlp_classifier(
    mlp_artifact.model,
    prepared_for_mlp.X_test,
    threshold=0.5,
)
save_mlp_artifact(mlp_artifact)
```

The validation set controls early stopping; the test set is not used to select
the epoch or model configuration.

## Random Forest

The Random Forest uses the same seven numeric telemetry features in their
original units; `select_random_forest_features` selects and orders them without
scaling. The predictor uses the same selector, so raw telemetry DataFrames can
be supplied consistently at inference:

```python
from ml_service.models.random_forest import (
    create_random_forest_model,
    predict_random_forest,
    select_random_forest_features,
)

forest = create_random_forest_model()
forest.fit(
    select_random_forest_features(training_rows),
    training_rows["MachineFailureNext24h"],
)
forest_predictions = predict_random_forest(forest, test_rows)
```

Its initial settings are 200 trees, depth 15, balanced class weights, and
`n_jobs=-1`. Keep `test_rows` separate from any model or threshold selection.

## Model evaluation

Run the end-to-end evaluation pipeline:

```powershell
uv run python -m ml_service.evaluation.runner
```

The runner trains all three models on the shared temporal training split,
selects each model's decision threshold by validation F1, ranks candidates by
validation PR-AUC, then evaluates only the selected candidate on the test set
once. It writes CSV metrics and threshold sweeps, PNG plots, run metadata, and
a Markdown summary to `reports/evaluation/`, including
`evaluation_results.xlsx`, `validation_results.json`, and
`final_test_results.json`. Progress for each training/evaluation stage is
logged to the console. Synthetic-data results do not establish performance on
real machine telemetry.

## API Documentation

Once the application is running:

- Swagger UI: http://127.0.0.1:8000/docs
- Health endpoint: http://127.0.0.1:8000/health

## Tests

Run automated tests:

```powershell
uv run pytest
```

## Code Quality

Run linting:

```powershell
uv run ruff check .
```

Format code:

```powershell
uv run ruff format .
```

Check formatting:

```powershell
uv run ruff format --check .
```
