import numpy as np
import pandas as pd
import pytest

from ml_service.datasets.constants import NUMERIC_FEATURE_COLUMNS
from ml_service.models.logistic_regression import (
    predict_logistic_regression,
)
from ml_service.models.neural_network import (
    predict_mlp_classifier,
    train_mlp_classifier,
)
from ml_service.models.random_forest import (
    create_random_forest_model,
    predict_random_forest,
    select_random_forest_features,
)
from ml_service.preprocessing import prepare_dataset
from ml_service.preprocessing.pipeline import PreparedDataset
from ml_service.training import train_logistic_regression


@pytest.fixture
def telemetry_dataset() -> pd.DataFrame:
    rows = []
    timestamps = pd.date_range("2025-01-01", periods=100, freq="h")

    for machine_index, machine_id in enumerate(("M001", "M002")):
        failure_indices = {6, 45, 80} if machine_index == 0 else {7, 46, 81}

        for timestamp_index, timestamp in enumerate(timestamps):
            value = float(timestamp_index + machine_index)
            rows.append(
                {
                    "MachineId": machine_id,
                    "Timestamp": timestamp,
                    **{
                        feature: value + feature_index
                        for feature_index, feature in enumerate(NUMERIC_FEATURE_COLUMNS)
                    },
                    "MachineFailureNext24h": int(timestamp_index in failure_indices),
                }
            )

    return pd.DataFrame(rows)


def _raw_temporal_splits(
    dataset: pd.DataFrame,
    prepared: PreparedDataset,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered_dataset = dataset.sort_values(
        ["Timestamp", "MachineId"],
        kind="stable",
    ).reset_index(drop=True)
    if prepared.X_validation is None:
        raise ValueError("The shared split must include validation data.")

    train_features = select_random_forest_features(
        ordered_dataset.loc[prepared.X_train.index]
    )
    validation_features = select_random_forest_features(
        ordered_dataset.loc[prepared.X_validation.index]
    )
    test_features = select_random_forest_features(
        ordered_dataset.loc[prepared.X_test.index]
    )
    return train_features, validation_features, test_features


def test_three_models_share_temporal_rows_and_feature_schema(
    telemetry_dataset: pd.DataFrame,
) -> None:
    prepared = prepare_dataset(telemetry_dataset, validation_size=0.2)
    forest_train, forest_validation, forest_test = _raw_temporal_splits(
        telemetry_dataset,
        prepared,
    )
    assert prepared.X_validation is not None
    assert prepared.y_validation is not None

    logistic = train_logistic_regression(
        prepared.X_train,
        prepared.y_train,
        preprocessor=prepared.preprocessor,
        class_weight=prepared.class_weight,
    )
    neural_network = train_mlp_classifier(
        prepared,
        max_epochs=3,
        patience=2,
    )
    forest_model = create_random_forest_model(
        n_estimators=20,
        n_jobs=1,
    ).fit(forest_train, prepared.y_train)

    logistic_predictions = predict_logistic_regression(
        logistic.model,
        prepared.X_test,
    )
    neural_predictions = predict_mlp_classifier(
        neural_network.model,
        prepared.X_test,
    )
    forest_predictions = predict_random_forest(
        forest_model,
        forest_test,
    )

    assert prepared.X_train.index.equals(forest_train.index)
    assert prepared.X_test.index.equals(forest_test.index)
    assert prepared.X_validation.index.equals(forest_validation.index)
    assert prepared.y_train.index.equals(forest_train.index)
    assert prepared.y_validation.index.equals(forest_validation.index)
    assert prepared.y_test.index.equals(forest_test.index)
    assert prepared.X_train.columns.tolist() == NUMERIC_FEATURE_COLUMNS
    assert prepared.X_test.columns.tolist() == NUMERIC_FEATURE_COLUMNS
    assert prepared.X_validation.columns.tolist() == NUMERIC_FEATURE_COLUMNS
    assert forest_train.columns.tolist() == NUMERIC_FEATURE_COLUMNS
    assert forest_validation.columns.tolist() == NUMERIC_FEATURE_COLUMNS
    assert forest_test.columns.tolist() == NUMERIC_FEATURE_COLUMNS
    assert logistic.model.feature_names_in_.tolist() == NUMERIC_FEATURE_COLUMNS
    assert forest_model.feature_names_in_.tolist() == NUMERIC_FEATURE_COLUMNS
    assert neural_network.model.input_shape[-1] == len(NUMERIC_FEATURE_COLUMNS)
    assert len(logistic_predictions.predicted_labels) == len(prepared.y_test)
    assert len(neural_predictions.predicted_labels) == len(prepared.y_test)
    assert len(forest_predictions.predicted_labels) == len(prepared.y_test)


def test_temporal_splits_and_seeded_model_predictions_are_reproducible(
    telemetry_dataset: pd.DataFrame,
) -> None:
    prepared_first = prepare_dataset(
        telemetry_dataset,
        validation_size=0.2,
    )
    prepared_second = prepare_dataset(
        telemetry_dataset,
        validation_size=0.2,
    )
    pd.testing.assert_frame_equal(prepared_first.X_train, prepared_second.X_train)
    pd.testing.assert_frame_equal(
        prepared_first.X_validation, prepared_second.X_validation
    )
    pd.testing.assert_frame_equal(prepared_first.X_test, prepared_second.X_test)
    pd.testing.assert_series_equal(prepared_first.y_train, prepared_second.y_train)
    pd.testing.assert_series_equal(
        prepared_first.y_validation, prepared_second.y_validation
    )
    pd.testing.assert_series_equal(prepared_first.y_test, prepared_second.y_test)

    logistic_first = train_logistic_regression(
        prepared_first.X_train,
        prepared_first.y_train,
        preprocessor=prepared_first.preprocessor,
        class_weight=prepared_first.class_weight,
    )
    logistic_second = train_logistic_regression(
        prepared_second.X_train,
        prepared_second.y_train,
        preprocessor=prepared_second.preprocessor,
        class_weight=prepared_second.class_weight,
    )
    np.testing.assert_array_equal(
        predict_logistic_regression(
            logistic_first.model,
            prepared_first.X_test,
        ).failure_probabilities,
        predict_logistic_regression(
            logistic_second.model,
            prepared_second.X_test,
        ).failure_probabilities,
    )

    forest_train_first, forest_validation_first, forest_test_first = (
        _raw_temporal_splits(
            telemetry_dataset,
            prepared_first,
        )
    )
    forest_train_second, forest_validation_second, forest_test_second = (
        _raw_temporal_splits(
            telemetry_dataset,
            prepared_second,
        )
    )
    pd.testing.assert_frame_equal(
        forest_validation_first,
        forest_validation_second,
    )
    forest_first = create_random_forest_model(
        n_estimators=20,
        n_jobs=1,
    ).fit(forest_train_first, prepared_first.y_train)
    forest_second = create_random_forest_model(
        n_estimators=20,
        n_jobs=1,
    ).fit(forest_train_second, prepared_second.y_train)
    np.testing.assert_array_equal(
        predict_random_forest(
            forest_first,
            forest_test_first,
        ).failure_probabilities,
        predict_random_forest(
            forest_second,
            forest_test_second,
        ).failure_probabilities,
    )

    neural_first = train_mlp_classifier(
        prepared_first,
        max_epochs=3,
        patience=2,
    )
    neural_second = train_mlp_classifier(
        prepared_second,
        max_epochs=3,
        patience=2,
    )
    np.testing.assert_allclose(
        predict_mlp_classifier(
            neural_first.model,
            prepared_first.X_test,
        ).failure_probabilities,
        predict_mlp_classifier(
            neural_second.model,
            prepared_second.X_test,
        ).failure_probabilities,
        rtol=0.0,
        atol=1e-7,
    )
