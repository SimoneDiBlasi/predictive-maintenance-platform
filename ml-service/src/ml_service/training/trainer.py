import os
import pickle
import tempfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from ml_service.models.logistic_regression.model import (
    ClassWeight,
    LogisticRegressionArtifact,
    create_logistic_regression_model,
)
from ml_service.models.neural_network.mlp import MLPArtifact

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[3]
    / "artifacts"
    / "models"
    / "logistic_regression.joblib"
)
DEFAULT_MLP_MODEL_PATH = (
    Path(__file__).resolve().parents[3] / "artifacts" / "models" / "mlp_classifier.zip"
)


@dataclass(frozen=True)
class _MLPArtifactMetadata:
    preprocessor: Pipeline
    class_weight: dict[int, float]
    best_epoch: int
    epochs_trained: int
    best_validation_loss: float
    validation_loss_history: tuple[float, ...]
    training_history: dict[str, tuple[float, ...]]


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    preprocessor: Pipeline,
    class_weight: ClassWeight = "balanced",
) -> LogisticRegressionArtifact:
    """Fit Logistic Regression on prepared training data."""
    if X_train.empty or y_train.empty:
        raise ValueError("Training features and target must not be empty.")

    if len(X_train) != len(y_train):
        raise ValueError("Training features and target must have equal lengths.")

    if not X_train.index.equals(y_train.index):
        raise ValueError("Training feature and target indices must match.")

    if set(y_train.unique()) != {0, 1}:
        raise ValueError("Training target must contain both classes 0 and 1.")

    check_is_fitted(preprocessor)
    expected_columns = getattr(preprocessor, "feature_names_in_", None)

    if expected_columns is not None and not np.array_equal(
        X_train.columns.to_numpy(),
        expected_columns,
    ):
        raise ValueError(
            "Training feature names and order must match the fitted preprocessor."
        )

    if not np.isfinite(X_train.to_numpy(dtype=float)).all():
        raise ValueError("Training features must contain only finite values.")

    if isinstance(class_weight, dict) and (
        set(class_weight) != {0, 1}
        or any(
            not np.isfinite(weight) or weight <= 0 for weight in class_weight.values()
        )
    ):
        raise ValueError(
            "class_weight must contain positive finite weights for classes 0 and 1."
        )

    model = create_logistic_regression_model(class_weight=class_weight)
    model.fit(X_train, y_train)

    return LogisticRegressionArtifact(
        model=model,
        preprocessor=preprocessor,
        class_weight=class_weight,
    )


def save_logistic_regression_artifact(
    artifact: LogisticRegressionArtifact,
    path: Path = DEFAULT_MODEL_PATH,
) -> Path:
    """Save both the estimator and its fitted preprocessing pipeline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    return path


def load_logistic_regression_artifact(
    path: Path = DEFAULT_MODEL_PATH,
) -> LogisticRegressionArtifact:
    """Load an artifact produced by this service from a trusted path."""
    try:
        artifact = joblib.load(path)
    except (
        OSError,
        EOFError,
        ValueError,
        pickle.UnpicklingError,
        ImportError,
        AttributeError,
        KeyError,
    ) as error:
        raise RuntimeError(
            f"Could not load Logistic Regression artifact from '{path}'."
        ) from error

    if not isinstance(artifact, LogisticRegressionArtifact):
        raise TypeError("The file does not contain a LogisticRegressionArtifact.")

    return artifact


def save_mlp_artifact(
    artifact: MLPArtifact,
    path: Path = DEFAULT_MLP_MODEL_PATH,
) -> Path:
    """Save the TensorFlow model and preprocessing metadata as one archive."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=path.parent) as temp_directory:
        temp_path = Path(temp_directory)
        model_path = temp_path / "model.keras"
        metadata_path = temp_path / "metadata.joblib"
        archive_path = temp_path / "mlp-artifact.zip"
        artifact.model.save(model_path)
        joblib.dump(
            _MLPArtifactMetadata(
                preprocessor=artifact.preprocessor,
                class_weight=artifact.class_weight,
                best_epoch=artifact.best_epoch,
                epochs_trained=artifact.epochs_trained,
                best_validation_loss=artifact.best_validation_loss,
                validation_loss_history=artifact.validation_loss_history,
                training_history=artifact.training_history,
            ),
            metadata_path,
        )

        with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
            archive.write(model_path, arcname="model.keras")
            archive.write(metadata_path, arcname="metadata.joblib")

        os.replace(archive_path, path)

    return path


def load_mlp_artifact(
    path: Path = DEFAULT_MLP_MODEL_PATH,
) -> MLPArtifact:
    """Load a TensorFlow MLP bundle produced by this service."""
    try:
        with ZipFile(path) as archive:
            model_contents = archive.read("model.keras")
            metadata_contents = archive.read("metadata.joblib")

        with tempfile.TemporaryDirectory() as temp_directory:
            model_path = Path(temp_directory) / "model.keras"
            model_path.write_bytes(model_contents)
            model = tf.keras.models.load_model(model_path)

        metadata = joblib.load(BytesIO(metadata_contents))
    except (
        OSError,
        EOFError,
        ValueError,
        TypeError,
        pickle.UnpicklingError,
        ImportError,
        AttributeError,
        BadZipFile,
        KeyError,
    ) as error:
        raise RuntimeError(
            f"Could not load TensorFlow MLP artifact from '{path}'."
        ) from error

    if not isinstance(metadata, _MLPArtifactMetadata) or not hasattr(
        metadata,
        "training_history",
    ):
        raise TypeError("The archive does not contain TensorFlow MLP metadata.")

    return MLPArtifact(
        model=model,
        preprocessor=metadata.preprocessor,
        class_weight=metadata.class_weight,
        best_epoch=metadata.best_epoch,
        epochs_trained=metadata.epochs_trained,
        best_validation_loss=metadata.best_validation_loss,
        validation_loss_history=metadata.validation_loss_history,
        training_history=metadata.training_history,
    )
