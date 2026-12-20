from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted

from ml_service.datasets.constants import NUMERIC_FEATURE_COLUMNS

type RandomForestClassWeight = Literal["balanced"] | dict[int, float]


@dataclass(frozen=True)
class RandomForestArtifact:
    model: RandomForestClassifier
    class_weight: RandomForestClassWeight


@dataclass(frozen=True)
class RandomForestPredictions:
    predicted_labels: np.ndarray
    failure_probabilities: np.ndarray


def create_random_forest_model(
    n_estimators: int = 200,
    max_depth: int | None = 15,
    min_samples_split: int = 10,
    min_samples_leaf: int = 5,
    max_features: str | float | None = "sqrt",
    class_weight: RandomForestClassWeight = "balanced",
    random_state: int | None = 42,
    n_jobs: int | None = -1,
) -> RandomForestClassifier:
    """Create the initial, configurable Random Forest classifier."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=n_jobs,
    )


def select_random_forest_features(dataset: pd.DataFrame) -> pd.DataFrame:
    """Select the original numeric telemetry features without scaling."""
    if not isinstance(dataset, pd.DataFrame):
        raise TypeError("Random Forest features must be provided as a DataFrame.")

    if not dataset.columns.is_unique:
        raise ValueError("Random Forest input column names must be unique.")

    missing_columns = [
        column for column in NUMERIC_FEATURE_COLUMNS if column not in dataset.columns
    ]

    if missing_columns:
        raise ValueError(
            "Random Forest input is missing required feature(s): "
            + ", ".join(missing_columns)
        )

    features = dataset.loc[:, NUMERIC_FEATURE_COLUMNS].copy()

    try:
        numeric_features = features.to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Random Forest features must contain numeric values."
        ) from error

    if not np.isfinite(numeric_features).all():
        raise ValueError("Random Forest features must contain only finite values.")

    return features


def predict_random_forest(
    model: RandomForestClassifier,
    features: pd.DataFrame | np.ndarray,
    threshold: float = 0.5,
) -> RandomForestPredictions:
    """Return predicted classes and probabilities for failure class 1."""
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
        selected_features = select_random_forest_features(features)
        expected_columns = getattr(model, "feature_names_in_", None)

        if expected_columns is not None and not np.array_equal(
            selected_features.columns.to_numpy(),
            expected_columns,
        ):
            raise ValueError(
                "Input feature names and order must match the fitted model."
            )

        feature_count = selected_features.shape[1]
        prediction_features: pd.DataFrame | np.ndarray = selected_features
    else:
        prediction_features = np.asarray(features)

        if prediction_features.ndim != 2:
            raise ValueError("Input features must be a two-dimensional array.")

        feature_count = prediction_features.shape[1]

    if feature_count != model.n_features_in_:
        raise ValueError(
            f"Expected {model.n_features_in_} input features, received {feature_count}."
        )

    try:
        numeric_features = np.asarray(prediction_features, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Random Forest features must be numeric.") from error

    if not np.isfinite(numeric_features).all():
        raise ValueError("Random Forest features must contain only finite values.")

    failure_probabilities = model.predict_proba(prediction_features)[
        :, positive_class_indices[0]
    ]

    if (
        not np.isfinite(failure_probabilities).all()
        or ((failure_probabilities < 0.0) | (failure_probabilities > 1.0)).any()
    ):
        raise RuntimeError("The fitted Random Forest returned invalid probabilities.")

    return RandomForestPredictions(
        predicted_labels=(failure_probabilities >= threshold).astype(int),
        failure_probabilities=failure_probabilities,
    )
