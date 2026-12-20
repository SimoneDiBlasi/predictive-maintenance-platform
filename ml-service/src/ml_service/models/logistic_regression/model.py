from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

type ClassWeight = Literal["balanced"] | dict[int, float]


@dataclass(frozen=True)
class LogisticRegressionArtifact:
    model: LogisticRegression
    preprocessor: Pipeline
    class_weight: ClassWeight


@dataclass(frozen=True)
class LogisticRegressionPredictions:
    predicted_labels: np.ndarray
    failure_probabilities: np.ndarray


def create_logistic_regression_model(
    class_weight: ClassWeight = "balanced",
) -> LogisticRegression:
    """Create the configured Logistic Regression baseline."""
    return LogisticRegression(
        C=1.0,
        max_iter=1000,
        solver="lbfgs",
        class_weight=class_weight,
        random_state=42,
    )


def predict_logistic_regression(
    model: LogisticRegression,
    features: pd.DataFrame | np.ndarray,
    threshold: float = 0.5,
) -> LogisticRegressionPredictions:
    """Return predicted classes and probabilities for the positive class."""
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not isfinite(threshold)
        or not 0.0 <= threshold <= 1.0
    ):
        raise ValueError("threshold must be a finite number between 0 and 1.")

    check_is_fitted(model)
    positive_class_indices = np.flatnonzero(model.classes_ == 1)

    if len(positive_class_indices) != 1:
        raise ValueError("The fitted model must contain the positive class labeled 1.")

    if isinstance(features, pd.DataFrame):
        expected_columns = getattr(model, "feature_names_in_", None)

        if expected_columns is not None and not np.array_equal(
            features.columns.to_numpy(),
            expected_columns,
        ):
            raise ValueError(
                "Input feature names and order must match the fitted model."
            )

        feature_count = features.shape[1]
    else:
        feature_array = np.asarray(features)

        if feature_array.ndim != 2:
            raise ValueError("Input features must be a two-dimensional array.")

        feature_count = feature_array.shape[1]

    if feature_count != model.n_features_in_:
        raise ValueError(
            f"Expected {model.n_features_in_} input features, received {feature_count}."
        )

    try:
        numeric_features = np.asarray(features, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Input features must contain numeric values.") from error

    if not np.isfinite(numeric_features).all():
        raise ValueError("Input features must contain only finite values.")

    failure_probabilities = model.predict_proba(features)[:, positive_class_indices[0]]

    if (
        not np.isfinite(failure_probabilities).all()
        or ((failure_probabilities < 0.0) | (failure_probabilities > 1.0)).any()
    ):
        raise RuntimeError("The fitted model returned invalid probabilities.")

    return LogisticRegressionPredictions(
        predicted_labels=(failure_probabilities >= threshold).astype(int),
        failure_probabilities=failure_probabilities,
    )
