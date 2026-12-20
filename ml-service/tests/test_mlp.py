from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

from ml_service.datasets.constants import NUMERIC_FEATURE_COLUMNS
from ml_service.models.neural_network import (
    MLPArtifact,
    create_mlp_classifier,
    predict_mlp_classifier,
)
from ml_service.preprocessing import prepare_dataset
from ml_service.training import (
    load_mlp_artifact,
    save_mlp_artifact,
    train_mlp_classifier,
)


@pytest.fixture
def prepared_mlp_dataset():
    rows = []
    timestamps = pd.date_range("2025-01-01", periods=100, freq="h")

    for machine_index, machine_id in enumerate(("M001", "M002")):
        for timestamp_index, timestamp in enumerate(timestamps):
            positive_indices = {6, 45, 80} if machine_index == 0 else {7, 46, 81}
            value = float(timestamp_index + machine_index)

            rows.append(
                {
                    "MachineId": machine_id,
                    "Timestamp": timestamp,
                    "Temperature_C": value,
                    "Vibration_mm_s": value + 1,
                    "RotationalSpeed_RPM": value + 2,
                    "Load_Percent": value + 3,
                    "Pressure_bar": value + 4,
                    "Current_A": value + 5,
                    "OperatingHours": value + 6,
                    "MachineFailureNext24h": int(timestamp_index in positive_indices),
                }
            )

    return prepare_dataset(
        pd.DataFrame(rows),
        validation_size=0.2,
    )


def test_create_mlp_uses_tensorflow_architecture() -> None:
    model = create_mlp_classifier()

    assert [layer.units for layer in model.layers] == [64, 32, 1]
    assert [layer.activation.__name__ for layer in model.layers] == [
        "relu",
        "relu",
        "sigmoid",
    ]
    assert isinstance(model.optimizer, tf.keras.optimizers.Adam)
    assert model.optimizer.learning_rate.numpy() == pytest.approx(0.001)
    assert model.loss == "binary_crossentropy"


def test_train_mlp_uses_training_class_weights_and_temporal_validation(
    prepared_mlp_dataset,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_fit = tf.keras.Model.fit
    fit_arguments: list[dict] = []

    def record_fit(model: tf.keras.Model, *args, **kwargs):
        fit_arguments.append(kwargs)
        return original_fit(model, *args, **kwargs)

    monkeypatch.setattr(tf.keras.Model, "fit", record_fit)
    artifact = train_mlp_classifier(
        prepared_mlp_dataset,
        max_epochs=4,
        patience=2,
    )

    assert isinstance(artifact, MLPArtifact)
    assert artifact.class_weight == prepared_mlp_dataset.class_weight
    assert 1 <= artifact.best_epoch <= artifact.epochs_trained <= 4
    assert len(artifact.validation_loss_history) == artifact.epochs_trained
    assert artifact.best_validation_loss == min(
        artifact.validation_loss_history[: artifact.best_epoch]
    )
    assert len(fit_arguments) == 1
    assert fit_arguments[0]["class_weight"] == prepared_mlp_dataset.class_weight
    assert len(fit_arguments[0]["validation_data"][0]) == len(
        prepared_mlp_dataset.y_validation
    )
    assert fit_arguments[0]["validation_data"][1].shape == (
        len(prepared_mlp_dataset.y_validation),
    )


def test_mlp_early_stopping_uses_validation_loss(
    prepared_mlp_dataset,
) -> None:
    artifact = train_mlp_classifier(
        prepared_mlp_dataset,
        max_epochs=20,
        patience=2,
        min_delta=1_000_000.0,
    )

    assert artifact.best_epoch == 1
    assert artifact.epochs_trained == 3


def test_mlp_prediction_returns_classes_and_failure_probabilities(
    prepared_mlp_dataset,
) -> None:
    artifact = train_mlp_classifier(
        prepared_mlp_dataset,
        max_epochs=3,
        patience=2,
    )

    predictions = predict_mlp_classifier(
        artifact.model,
        prepared_mlp_dataset.X_test,
    )

    assert len(predictions.predicted_labels) == len(prepared_mlp_dataset.y_test)
    assert len(predictions.failure_probabilities) == len(prepared_mlp_dataset.y_test)
    assert set(np.unique(predictions.predicted_labels)).issubset({0, 1})
    assert np.isfinite(predictions.failure_probabilities).all()
    assert (
        (predictions.failure_probabilities >= 0)
        & (predictions.failure_probabilities <= 1)
    ).all()


def test_predict_mlp_rejects_incompatible_feature_order(
    prepared_mlp_dataset,
) -> None:
    artifact = train_mlp_classifier(
        prepared_mlp_dataset,
        max_epochs=2,
        patience=1,
    )

    with pytest.raises(ValueError, match="feature names and order"):
        predict_mlp_classifier(
            artifact.model,
            prepared_mlp_dataset.X_test[NUMERIC_FEATURE_COLUMNS[::-1]],
        )


def test_save_and_load_mlp_preserves_predictions_and_preprocessor(
    prepared_mlp_dataset,
    tmp_path: Path,
) -> None:
    artifact = train_mlp_classifier(
        prepared_mlp_dataset,
        max_epochs=3,
        patience=2,
    )
    path = save_mlp_artifact(
        artifact,
        tmp_path / "nested" / "mlp.zip",
    )
    loaded = load_mlp_artifact(path)
    actual_predictions = predict_mlp_classifier(
        loaded.model,
        prepared_mlp_dataset.X_test,
    )
    expected_predictions = predict_mlp_classifier(
        artifact.model,
        prepared_mlp_dataset.X_test,
    )

    assert isinstance(loaded, MLPArtifact)
    assert loaded.preprocessor is not None
    assert loaded.best_epoch == artifact.best_epoch
    assert loaded.training_history == artifact.training_history
    assert loaded.preprocessor.named_steps["scaler"].mean_ == pytest.approx(
        artifact.preprocessor.named_steps["scaler"].mean_
    )
    assert actual_predictions.failure_probabilities == pytest.approx(
        expected_predictions.failure_probabilities
    )


def test_load_mlp_artifact_reports_corrupt_file(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.zip"
    path.write_bytes(b"not an MLP artifact")

    with pytest.raises(RuntimeError, match="Could not load TensorFlow MLP"):
        load_mlp_artifact(path)


def test_train_mlp_requires_temporal_validation(
    prepared_mlp_dataset,
) -> None:
    prepared_without_validation = replace(
        prepared_mlp_dataset,
        X_validation=None,
        y_validation=None,
        validation_start_timestamp=None,
    )

    with pytest.raises(ValueError, match="requires a chronological validation"):
        train_mlp_classifier(prepared_without_validation)
