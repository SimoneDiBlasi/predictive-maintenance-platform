import numpy as np
import pandas as pd
import pytest

from ml_service.datasets.constants import NUMERIC_FEATURE_COLUMNS
from ml_service.models.random_forest import (
    create_random_forest_model,
    predict_random_forest,
    select_random_forest_features,
)


@pytest.fixture
def raw_telemetry() -> pd.DataFrame:
    rows = []

    for index in range(80):
        value = float(index)
        row = {
            "MachineId": f"M{index % 2:03}",
            "Timestamp": pd.Timestamp("2025-01-01") + pd.Timedelta(hours=index),
            "MachineFailureNext24h": int(index % 10 == 0),
        }
        row.update(
            {
                column: value + feature_index
                for feature_index, column in enumerate(NUMERIC_FEATURE_COLUMNS)
            }
        )
        rows.append(row)

    return pd.DataFrame(rows)


def test_create_random_forest_uses_initial_configuration() -> None:
    model = create_random_forest_model()

    assert model.n_estimators == 200
    assert model.max_depth == 15
    assert model.min_samples_split == 10
    assert model.min_samples_leaf == 5
    assert model.max_features == "sqrt"
    assert model.class_weight == "balanced"
    assert model.random_state == 42
    assert model.n_jobs == -1


def test_select_random_forest_features_preserves_raw_values_and_order(
    raw_telemetry: pd.DataFrame,
) -> None:
    features = select_random_forest_features(raw_telemetry)

    assert features.columns.tolist() == NUMERIC_FEATURE_COLUMNS
    assert features.index.equals(raw_telemetry.index)
    assert features.equals(raw_telemetry[NUMERIC_FEATURE_COLUMNS])
    assert features.iloc[0].tolist() == list(range(len(NUMERIC_FEATURE_COLUMNS)))


def test_predict_returns_labels_and_valid_failure_probabilities(
    raw_telemetry: pd.DataFrame,
) -> None:
    features = select_random_forest_features(raw_telemetry)
    target = raw_telemetry["MachineFailureNext24h"]
    model = create_random_forest_model(
        n_estimators=20,
        n_jobs=1,
    ).fit(features, target)

    predictions = predict_random_forest(model, raw_telemetry)

    assert set(np.unique(predictions.predicted_labels)).issubset({0, 1})
    assert len(predictions.predicted_labels) == len(raw_telemetry)
    assert np.isfinite(predictions.failure_probabilities).all()
    assert (
        (predictions.failure_probabilities >= 0.0)
        & (predictions.failure_probabilities <= 1.0)
    ).all()


def test_predict_uses_configurable_threshold(
    raw_telemetry: pd.DataFrame,
) -> None:
    features = select_random_forest_features(raw_telemetry)
    target = raw_telemetry["MachineFailureNext24h"]
    model = create_random_forest_model(n_estimators=20, n_jobs=1).fit(
        features,
        target,
    )

    always_positive = predict_random_forest(
        model,
        features,
        threshold=0.0,
    )
    always_negative = predict_random_forest(
        model,
        features,
        threshold=1.0,
    )

    assert set(always_positive.predicted_labels) == {1}
    assert set(always_negative.predicted_labels) == {0}


@pytest.mark.parametrize("threshold", [-0.01, 1.01, np.nan, np.inf, True])
def test_predict_rejects_invalid_threshold(
    raw_telemetry: pd.DataFrame,
    threshold: float,
) -> None:
    features = select_random_forest_features(raw_telemetry)
    model = create_random_forest_model(n_estimators=5, n_jobs=1).fit(
        features,
        raw_telemetry["MachineFailureNext24h"],
    )

    with pytest.raises(ValueError, match="between 0 and 1"):
        predict_random_forest(model, features, threshold=threshold)


def test_predict_rejects_missing_or_non_finite_features(
    raw_telemetry: pd.DataFrame,
) -> None:
    features = select_random_forest_features(raw_telemetry)

    with pytest.raises(ValueError, match="missing required feature"):
        select_random_forest_features(features.drop(columns=["Current_A"]))

    features.loc[0, "Temperature_C"] = np.inf

    with pytest.raises(ValueError, match="only finite values"):
        select_random_forest_features(features)
