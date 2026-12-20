from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_service.datasets.constants import NUMERIC_FEATURE_COLUMNS
from ml_service.models.logistic_regression import (
    LogisticRegressionArtifact,
    create_logistic_regression_model,
    predict_logistic_regression,
)
from ml_service.training import (
    load_logistic_regression_artifact,
    save_logistic_regression_artifact,
    train_logistic_regression,
)


@pytest.fixture
def training_data() -> tuple[pd.DataFrame, pd.Series, Pipeline, pd.DataFrame]:
    raw_features = pd.DataFrame(
        np.tile(np.linspace(-3.0, 3.0, 12).reshape(-1, 1), (1, 7)),
        columns=NUMERIC_FEATURE_COLUMNS,
    )
    target = pd.Series([0] * 8 + [1] * 4, name="MachineFailureNext24h")
    preprocessor = Pipeline([("scaler", StandardScaler())])
    scaled_features = pd.DataFrame(
        preprocessor.fit_transform(raw_features),
        columns=NUMERIC_FEATURE_COLUMNS,
    )

    return raw_features, target, preprocessor, scaled_features


def test_create_model_uses_baseline_configuration() -> None:
    model = create_logistic_regression_model()

    assert model.C == 1.0
    assert model.max_iter == 1000
    assert model.solver == "lbfgs"
    assert model.class_weight == "balanced"
    assert model.random_state == 42


def test_train_fits_model_with_prepared_class_weights(
    training_data: tuple[pd.DataFrame, pd.Series, Pipeline, pd.DataFrame],
) -> None:
    _, target, preprocessor, scaled_features = training_data
    weights = {0: 0.75, 1: 1.5}

    artifact = train_logistic_regression(
        scaled_features,
        target,
        preprocessor=preprocessor,
        class_weight=weights,
    )

    assert isinstance(artifact, LogisticRegressionArtifact)
    assert artifact.model.classes_.tolist() == [0, 1]
    assert artifact.model.class_weight == weights
    assert artifact.preprocessor is preprocessor
    assert artifact.model.n_iter_[0] <= artifact.model.max_iter


def test_predict_returns_labels_and_failure_probabilities(
    training_data: tuple[pd.DataFrame, pd.Series, Pipeline, pd.DataFrame],
) -> None:
    _, target, preprocessor, scaled_features = training_data
    artifact = train_logistic_regression(
        scaled_features,
        target,
        preprocessor=preprocessor,
    )

    predictions = predict_logistic_regression(
        artifact.model,
        scaled_features,
    )
    positive_class_index = artifact.model.classes_.tolist().index(1)

    assert predictions.predicted_labels.tolist() == (
        artifact.model.predict(scaled_features).tolist()
    )
    assert predictions.failure_probabilities == pytest.approx(
        artifact.model.predict_proba(scaled_features)[:, positive_class_index]
    )
    assert np.isfinite(predictions.failure_probabilities).all()
    assert (
        (predictions.failure_probabilities >= 0.0)
        & (predictions.failure_probabilities <= 1.0)
    ).all()


def test_predict_uses_configurable_threshold(
    training_data: tuple[pd.DataFrame, pd.Series, Pipeline, pd.DataFrame],
) -> None:
    _, target, preprocessor, scaled_features = training_data
    artifact = train_logistic_regression(
        scaled_features,
        target,
        preprocessor=preprocessor,
    )

    always_positive = predict_logistic_regression(
        artifact.model,
        scaled_features,
        threshold=0.0,
    )
    always_negative = predict_logistic_regression(
        artifact.model,
        scaled_features,
        threshold=1.0,
    )

    assert set(always_positive.predicted_labels) == {1}
    assert set(always_negative.predicted_labels) == {0}


@pytest.mark.parametrize("threshold", [-0.01, 1.01, np.nan, np.inf, True])
def test_predict_rejects_invalid_threshold(
    training_data: tuple[pd.DataFrame, pd.Series, Pipeline, pd.DataFrame],
    threshold: float,
) -> None:
    _, target, preprocessor, scaled_features = training_data
    artifact = train_logistic_regression(
        scaled_features,
        target,
        preprocessor=preprocessor,
    )

    with pytest.raises(ValueError, match="between 0 and 1"):
        predict_logistic_regression(
            artifact.model,
            scaled_features,
            threshold=threshold,
        )


def test_predict_rejects_incompatible_feature_order(
    training_data: tuple[pd.DataFrame, pd.Series, Pipeline, pd.DataFrame],
) -> None:
    _, target, preprocessor, scaled_features = training_data
    artifact = train_logistic_regression(
        scaled_features,
        target,
        preprocessor=preprocessor,
    )

    with pytest.raises(ValueError, match="names and order"):
        predict_logistic_regression(
            artifact.model,
            scaled_features[NUMERIC_FEATURE_COLUMNS[::-1]],
        )


def test_save_and_load_preserves_model_and_preprocessor(
    training_data: tuple[pd.DataFrame, pd.Series, Pipeline, pd.DataFrame],
    tmp_path: Path,
) -> None:
    raw_features, target, preprocessor, scaled_features = training_data
    artifact = train_logistic_regression(
        scaled_features,
        target,
        preprocessor=preprocessor,
    )

    path = save_logistic_regression_artifact(
        artifact,
        tmp_path / "nested" / "baseline.joblib",
    )
    loaded = load_logistic_regression_artifact(path)
    transformed_features = pd.DataFrame(
        loaded.preprocessor.transform(raw_features),
        columns=NUMERIC_FEATURE_COLUMNS,
    )

    assert path.is_file()
    assert isinstance(loaded, LogisticRegressionArtifact)
    assert loaded.model.get_params() == artifact.model.get_params()
    assert loaded.preprocessor.named_steps["scaler"].mean_ == pytest.approx(
        preprocessor.named_steps["scaler"].mean_
    )
    assert predict_logistic_regression(
        loaded.model,
        transformed_features,
    ).failure_probabilities == pytest.approx(
        predict_logistic_regression(
            artifact.model,
            scaled_features,
        ).failure_probabilities
    )


def test_train_rejects_mismatched_training_lengths(
    training_data: tuple[pd.DataFrame, pd.Series, Pipeline, pd.DataFrame],
) -> None:
    _, target, preprocessor, scaled_features = training_data

    with pytest.raises(ValueError, match="equal lengths"):
        train_logistic_regression(
            scaled_features,
            target.iloc[:-1],
            preprocessor=preprocessor,
        )


def test_train_rejects_misaligned_training_indices(
    training_data: tuple[pd.DataFrame, pd.Series, Pipeline, pd.DataFrame],
) -> None:
    _, target, preprocessor, scaled_features = training_data
    misaligned_target = target.set_axis(target.index + 1)

    with pytest.raises(ValueError, match="indices must match"):
        train_logistic_regression(
            scaled_features,
            misaligned_target,
            preprocessor=preprocessor,
        )


def test_train_rejects_feature_order_mismatched_with_preprocessor(
    training_data: tuple[pd.DataFrame, pd.Series, Pipeline, pd.DataFrame],
) -> None:
    _, target, preprocessor, scaled_features = training_data

    with pytest.raises(ValueError, match="fitted preprocessor"):
        train_logistic_regression(
            scaled_features[NUMERIC_FEATURE_COLUMNS[::-1]],
            target,
            preprocessor=preprocessor,
        )


def test_train_rejects_invalid_class_weights(
    training_data: tuple[pd.DataFrame, pd.Series, Pipeline, pd.DataFrame],
) -> None:
    _, target, preprocessor, scaled_features = training_data

    with pytest.raises(ValueError, match="positive finite weights"):
        train_logistic_regression(
            scaled_features,
            target,
            preprocessor=preprocessor,
            class_weight={0: 0.0, 1: 1.0},
        )


def test_train_rejects_unfitted_preprocessor(
    training_data: tuple[pd.DataFrame, pd.Series, Pipeline, pd.DataFrame],
) -> None:
    _, target, _, scaled_features = training_data
    unfitted_preprocessor = Pipeline([("scaler", StandardScaler())])

    with pytest.raises(ValueError, match="fitted"):
        train_logistic_regression(
            scaled_features,
            target,
            preprocessor=unfitted_preprocessor,
        )


def test_load_logistic_regression_reports_corrupt_artifact(
    tmp_path: Path,
) -> None:
    path = tmp_path / "corrupt.joblib"
    path.write_bytes(b"not a serialized model")

    with pytest.raises(RuntimeError, match="Could not load Logistic Regression"):
        load_logistic_regression_artifact(path)
