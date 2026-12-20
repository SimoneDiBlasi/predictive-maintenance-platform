from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from ml_service.datasets.constants import NUMERIC_FEATURE_COLUMNS
from ml_service.preprocessing.pipeline import PreparedDataset


@dataclass(frozen=True)
class MLPArtifact:
    model: tf.keras.Model
    preprocessor: Pipeline
    class_weight: dict[int, float]
    best_epoch: int
    epochs_trained: int
    best_validation_loss: float
    validation_loss_history: tuple[float, ...]
    training_history: dict[str, tuple[float, ...]]


@dataclass(frozen=True)
class MLPPredictions:
    predicted_labels: np.ndarray
    failure_probabilities: np.ndarray


class _TemporalEarlyStopping(tf.keras.callbacks.Callback):
    def __init__(self, patience: int, min_delta: float) -> None:
        super().__init__()
        self.patience = patience
        self.min_delta = min_delta
        self.best_epoch = 0
        self.best_loss = float("inf")
        self.wait = 0
        self.best_weights: list[np.ndarray] | None = None

    def on_epoch_end(
        self,
        epoch: int,
        logs: dict[str, float] | None = None,
    ) -> None:
        if logs is None or "val_loss" not in logs:
            raise RuntimeError("Temporal early stopping requires validation loss.")

        validation_loss = float(logs["val_loss"])

        if not isfinite(validation_loss):
            raise RuntimeError("The MLP produced a non-finite validation loss.")

        if validation_loss < self.best_loss - self.min_delta:
            self.best_loss = validation_loss
            self.best_epoch = epoch + 1
            self.best_weights = self.model.get_weights()
            self.wait = 0
        else:
            self.wait += 1

        if self.wait >= self.patience:
            self.model.stop_training = True

    def on_train_end(self, logs: dict[str, float] | None = None) -> None:
        if self.best_weights is None:
            raise RuntimeError("MLP training did not produce a valid checkpoint.")

        self.model.set_weights(self.best_weights)


def create_mlp_classifier(
    input_features: int = len(NUMERIC_FEATURE_COLUMNS),
) -> tf.keras.Model:
    """Create and compile the initial two-hidden-layer TensorFlow MLP."""
    if input_features < 1:
        raise ValueError("input_features must be at least 1.")

    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(input_features,)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ],
        name="predictive_maintenance_mlp",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def predict_mlp_classifier(
    model: tf.keras.Model,
    features: pd.DataFrame | np.ndarray,
    threshold: float = 0.5,
) -> MLPPredictions:
    """Return predicted classes and probabilities for failure class 1."""
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not isfinite(threshold)
        or not 0.0 <= threshold <= 1.0
    ):
        raise ValueError("threshold must be a finite number between 0 and 1.")

    if (
        isinstance(features, pd.DataFrame)
        and features.columns.tolist() != NUMERIC_FEATURE_COLUMNS
    ):
        raise ValueError("Input feature names and order must match the MLP schema.")

    try:
        numeric_features = np.asarray(features, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError("Input features must contain numeric values.") from error

    if numeric_features.ndim != 2 or numeric_features.shape[1] != len(
        NUMERIC_FEATURE_COLUMNS
    ):
        raise ValueError(
            f"Expected a two-dimensional array with {len(NUMERIC_FEATURE_COLUMNS)} "
            "features."
        )

    if not np.isfinite(numeric_features).all():
        raise ValueError("Input features must contain only finite values.")

    probabilities = np.asarray(
        model.predict(numeric_features, verbose=0),
        dtype=float,
    ).reshape(-1)

    if (
        not np.isfinite(probabilities).all()
        or ((probabilities < 0.0) | (probabilities > 1.0)).any()
    ):
        raise RuntimeError("The fitted MLP returned invalid probabilities.")

    return MLPPredictions(
        predicted_labels=(probabilities >= threshold).astype(int),
        failure_probabilities=probabilities,
    )


def train_mlp_classifier(
    prepared: PreparedDataset,
    max_epochs: int = 100,
    patience: int = 10,
    min_delta: float = 1e-4,
) -> MLPArtifact:
    """Train with training-only class weights and temporal validation stopping."""
    if prepared.X_validation is None or prepared.y_validation is None:
        raise ValueError("MLP training requires a chronological validation split.")

    if max_epochs < 1:
        raise ValueError("max_epochs must be at least 1.")

    if patience < 1:
        raise ValueError("patience must be at least 1.")

    if not isfinite(min_delta) or min_delta < 0:
        raise ValueError("min_delta must be a finite non-negative value.")

    for split_name, features, labels in (
        ("training", prepared.X_train, prepared.y_train),
        ("validation", prepared.X_validation, prepared.y_validation),
    ):
        if not features.index.equals(labels.index):
            raise ValueError(f"The {split_name} feature and target indices must match.")

        if not np.array_equal(np.unique(labels), np.array([0, 1])):
            raise ValueError(
                f"The {split_name} split must contain both classes 0 and 1."
            )

        if features.columns.tolist() != NUMERIC_FEATURE_COLUMNS:
            raise ValueError(f"The {split_name} features do not match the MLP schema.")

        if not np.isfinite(features.to_numpy(dtype=float)).all():
            raise ValueError(f"The {split_name} features must be finite.")

    if set(prepared.class_weight) != {0, 1} or any(
        not isfinite(weight) or weight <= 0 for weight in prepared.class_weight.values()
    ):
        raise ValueError(
            "class_weight must contain positive finite weights for classes 0 and 1."
        )

    check_is_fitted(prepared.preprocessor)
    preprocessor_columns = getattr(
        prepared.preprocessor,
        "feature_names_in_",
        None,
    )

    if preprocessor_columns is not None and not np.array_equal(
        preprocessor_columns,
        NUMERIC_FEATURE_COLUMNS,
    ):
        raise ValueError("The fitted preprocessor feature schema is incompatible.")

    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    model = create_mlp_classifier()
    early_stopping = _TemporalEarlyStopping(
        patience=patience,
        min_delta=min_delta,
    )
    training_history = model.fit(
        prepared.X_train.to_numpy(dtype=np.float32),
        prepared.y_train.to_numpy(dtype=np.float32),
        validation_data=(
            prepared.X_validation.to_numpy(dtype=np.float32),
            prepared.y_validation.to_numpy(dtype=np.float32),
        ),
        class_weight=prepared.class_weight,
        epochs=max_epochs,
        batch_size=4096,
        callbacks=[early_stopping],
        shuffle=True,
        verbose=0,
    )
    saved_training_history = {
        name: tuple(float(value) for value in values)
        for name, values in training_history.history.items()
    }
    validation_loss_history = saved_training_history["val_loss"]

    return MLPArtifact(
        model=model,
        preprocessor=prepared.preprocessor,
        class_weight=prepared.class_weight,
        best_epoch=early_stopping.best_epoch,
        epochs_trained=len(validation_loss_history),
        best_validation_loss=early_stopping.best_loss,
        validation_loss_history=validation_loss_history,
        training_history=saved_training_history,
    )
