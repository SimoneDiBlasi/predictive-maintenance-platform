import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_service.datasets.constants import NUMERIC_FEATURE_COLUMNS
from ml_service.preprocessing.pipeline import PreparedDataset, prepare_dataset


@pytest.fixture
def temporal_dataset() -> pd.DataFrame:
    """Provide two machines with a 24-hour purge and imbalanced classes."""
    rows = []
    timestamps = pd.date_range("2025-01-01", periods=200, freq="h")

    for machine_index, machine_id in enumerate(("M001", "M002")):
        for timestamp_index, timestamp in enumerate(timestamps):
            is_positive = (machine_index == 0 and timestamp_index in {6, 48}) or (
                machine_index == 1 and timestamp_index in {7, 110}
            )
            if machine_index == 0 and timestamp_index in {109, 160}:
                is_positive = True
            value = float(timestamp_index + machine_index)
            if timestamp_index >= 109:
                value += 100_000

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
                    "MachineFailureNext24h": int(is_positive),
                }
            )

    return pd.DataFrame(rows)


def test_prepare_dataset_separates_features_and_splits_by_timestamp(
    temporal_dataset: pd.DataFrame,
) -> None:
    """The global split separates timestamps and purges the target horizon."""
    prepared = prepare_dataset(temporal_dataset)
    train_mask = temporal_dataset["Timestamp"] < prepared.train_cutoff_timestamp
    test_mask = temporal_dataset["Timestamp"] >= prepared.split_timestamp
    train_machines = set(temporal_dataset.loc[train_mask, "MachineId"])
    test_machines = set(temporal_dataset.loc[test_mask, "MachineId"])

    assert isinstance(prepared, PreparedDataset)
    assert prepared.X_train.columns.tolist() == NUMERIC_FEATURE_COLUMNS
    assert prepared.X_test.columns.tolist() == NUMERIC_FEATURE_COLUMNS
    assert "MachineId" not in prepared.X_train
    assert "Timestamp" not in prepared.X_train
    assert len(prepared.X_train) == int(train_mask.sum())
    assert len(prepared.X_test) == int(test_mask.sum())
    assert prepared.X_train.index.equals(prepared.y_train.index)
    assert prepared.X_test.index.equals(prepared.y_test.index)
    assert train_machines == test_machines == {"M001", "M002"}
    assert prepared.X_train.index.max() < prepared.X_test.index.min()
    assert prepared.train_cutoff_timestamp == (
        prepared.split_timestamp - pd.Timedelta(hours=24)
    )
    assert prepared.gap == pd.Timedelta(hours=24)
    assert prepared.purged_rows == 2 * 24
    assert temporal_dataset.loc[train_mask, "Timestamp"].max() < (
        prepared.train_cutoff_timestamp
    )
    assert temporal_dataset.loc[test_mask, "Timestamp"].min() == (
        prepared.split_timestamp
    )
    assert set(prepared.y_train.unique()) == {0, 1}
    assert set(prepared.y_test.unique()) == {0, 1}
    train_failure_rate = prepared.y_train.mean()
    test_failure_rate = prepared.y_test.mean()
    assert 0.0 < train_failure_rate < 1.0
    assert 0.0 < test_failure_rate < 1.0
    assert abs(train_failure_rate - test_failure_rate) < 0.01


def test_prepare_dataset_fits_scaler_on_training_data_only(
    temporal_dataset: pd.DataFrame,
) -> None:
    """Test-period values must not affect the fitted feature scaler."""
    prepared = prepare_dataset(temporal_dataset)
    scaler = prepared.preprocessor.named_steps["scaler"]
    raw_training_features = temporal_dataset.loc[
        temporal_dataset["Timestamp"] < prepared.train_cutoff_timestamp,
    ].sort_values(["Timestamp", "MachineId"], kind="stable")[NUMERIC_FEATURE_COLUMNS]
    raw_test_features = temporal_dataset.loc[
        temporal_dataset["Timestamp"] >= prepared.split_timestamp,
    ].sort_values(["Timestamp", "MachineId"], kind="stable")[NUMERIC_FEATURE_COLUMNS]

    assert isinstance(prepared.preprocessor, Pipeline)
    assert isinstance(scaler, StandardScaler)
    assert scaler.mean_ == pytest.approx(raw_training_features.mean().to_numpy())
    assert prepared.X_test.to_numpy() == pytest.approx(
        scaler.transform(raw_test_features)
    )
    assert prepared.X_train.columns.tolist() == prepared.X_test.columns.tolist()
    assert prepared.X_train.columns.tolist() == NUMERIC_FEATURE_COLUMNS
    assert prepared.X_train.notna().all().all()
    assert prepared.X_test.notna().all().all()
    assert np.isfinite(prepared.X_train.to_numpy()).all()
    assert np.isfinite(prepared.X_test.to_numpy()).all()


@pytest.mark.parametrize(
    ("invalid_value", "message"),
    [(np.nan, "missing value"), (np.inf, "non-finite value")],
)
def test_prepare_dataset_rejects_missing_or_non_finite_features(
    temporal_dataset: pd.DataFrame,
    invalid_value: float,
    message: str,
) -> None:
    temporal_dataset.loc[0, "Temperature_C"] = invalid_value

    with pytest.raises(ValueError, match=message):
        prepare_dataset(temporal_dataset)


def test_prepare_dataset_calculates_balanced_weights_from_training_target(
    temporal_dataset: pd.DataFrame,
) -> None:
    """Minority-class weight is calculated from training labels only."""
    prepared = prepare_dataset(temporal_dataset)

    assert prepared.class_weight[1] > prepared.class_weight[0]
    assert prepared.class_weight == pytest.approx(
        {
            0: len(prepared.y_train) / (2 * int((prepared.y_train == 0).sum())),
            1: len(prepared.y_train) / (2 * int((prepared.y_train == 1).sum())),
        }
    )
    assert prepared.y_test.value_counts().to_dict() == {0: 79, 1: 1}


def test_prepare_dataset_creates_temporal_validation_without_leakage(
    temporal_dataset: pd.DataFrame,
) -> None:
    """Validation is later than training and earlier than the final test."""
    prepared = prepare_dataset(temporal_dataset, validation_size=0.2)
    assert prepared.X_validation is not None
    assert prepared.y_validation is not None
    assert prepared.validation_start_timestamp is not None
    validation_end = prepared.split_timestamp - prepared.gap

    training_rows = temporal_dataset[
        temporal_dataset["Timestamp"] < prepared.train_cutoff_timestamp
    ]
    validation_rows = temporal_dataset[
        (temporal_dataset["Timestamp"] >= prepared.validation_start_timestamp)
        & (temporal_dataset["Timestamp"] < validation_end)
    ]
    test_rows = temporal_dataset[
        temporal_dataset["Timestamp"] >= prepared.split_timestamp
    ]

    assert training_rows["Timestamp"].max() < (prepared.train_cutoff_timestamp)
    assert validation_rows["Timestamp"].min() == (prepared.validation_start_timestamp)
    assert validation_rows["Timestamp"].max() < validation_end
    assert test_rows["Timestamp"].min() == prepared.split_timestamp
    assert len(training_rows) == len(prepared.X_train)
    assert len(validation_rows) == len(prepared.X_validation)
    assert len(test_rows) == len(prepared.X_test)
    assert prepared.purged_rows == 2 * 24 * 2
    assert set(prepared.y_train.unique()) == {0, 1}
    assert set(prepared.y_validation.unique()) == {0, 1}
    assert set(prepared.y_test.unique()) == {0, 1}
    assert set(training_rows["MachineId"]) == set(validation_rows["MachineId"])
    assert set(validation_rows["MachineId"]) == set(test_rows["MachineId"])
    assert prepared.X_validation.columns.tolist() == NUMERIC_FEATURE_COLUMNS


def test_prepare_dataset_fits_scaler_before_validation_window(
    temporal_dataset: pd.DataFrame,
) -> None:
    """Validation/test feature values cannot change training scaler stats."""
    prepared = prepare_dataset(temporal_dataset, validation_size=0.2)
    assert prepared.X_validation is not None
    assert prepared.validation_start_timestamp is not None
    raw_training_features = temporal_dataset.loc[
        temporal_dataset["Timestamp"] < prepared.train_cutoff_timestamp,
    ].sort_values(["Timestamp", "MachineId"], kind="stable")[NUMERIC_FEATURE_COLUMNS]
    scaler = prepared.preprocessor.named_steps["scaler"]

    assert scaler.mean_ == pytest.approx(raw_training_features.mean().to_numpy())
    assert prepared.X_validation.notna().all().all()
    assert np.isfinite(prepared.X_validation.to_numpy()).all()


@pytest.mark.parametrize("test_size", [0.0, 1.0, -0.1, 1.1])
def test_prepare_dataset_rejects_invalid_test_size(
    temporal_dataset: pd.DataFrame,
    test_size: float,
) -> None:
    with pytest.raises(ValueError, match="test_size"):
        prepare_dataset(temporal_dataset, test_size=test_size)


def test_prepare_dataset_rejects_training_split_with_one_class(
    temporal_dataset: pd.DataFrame,
) -> None:
    """A single-class training split cannot fit a binary classifier."""
    temporal_dataset.loc[
        temporal_dataset["Timestamp"] < pd.Timestamp("2025-01-06 16:00:00"),
        "MachineFailureNext24h",
    ] = 0

    with pytest.raises(ValueError, match="both target classes"):
        prepare_dataset(temporal_dataset)


def test_prepare_dataset_rejects_test_split_with_one_class(
    temporal_dataset: pd.DataFrame,
) -> None:
    """The holdout must contain both classes for meaningful evaluation."""
    temporal_dataset.loc[
        temporal_dataset["Timestamp"] >= pd.Timestamp("2025-01-07 16:00:00"),
        "MachineFailureNext24h",
    ] = 0

    with pytest.raises(ValueError, match="test split must contain both"):
        prepare_dataset(temporal_dataset)


def test_prepare_dataset_rejects_negative_gap(
    temporal_dataset: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="non-negative duration"):
        prepare_dataset(temporal_dataset, gap=pd.Timedelta(hours=-1))


@pytest.mark.parametrize("validation_size", [0.0, 1.0, -0.1, 1.1])
def test_prepare_dataset_rejects_invalid_validation_size(
    temporal_dataset: pd.DataFrame,
    validation_size: float,
) -> None:
    with pytest.raises(ValueError, match="validation_size"):
        prepare_dataset(temporal_dataset, validation_size=validation_size)


def test_prepare_dataset_does_not_modify_input(
    temporal_dataset: pd.DataFrame,
) -> None:
    original = temporal_dataset.copy(deep=True)

    prepare_dataset(temporal_dataset)

    pd.testing.assert_frame_equal(temporal_dataset, original)
