from pathlib import Path

import pandas as pd
import pytest

from ml_service.config import Settings
from ml_service.datasets.constants import (
    DATASET_FILENAME,
    IDENTIFIER_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    REQUIRED_COLUMNS,
    TIMESTAMP_COLUMN,
)
from ml_service.datasets.loader import load_dataset
from ml_service.datasets.summary import summarize_dataset
from ml_service.datasets.validation import validate_dataset
from ml_service.preprocessing import prepare_dataset


def test_load_dataset_reads_telemetry_schema_and_parses_timestamps(
    tmp_path: Path,
) -> None:
    """Loader should preserve IDs and parse the timestamp column."""
    csv_path = tmp_path / "telemetry.csv"
    pd.DataFrame(
        {
            "MachineId": ["M001", "M002"],
            "Timestamp": ["2025-01-01 00:00:00"] * 2,
            "Temperature_C": [80.0, 81.0],
            "Vibration_mm_s": [1.5, 1.6],
            "RotationalSpeed_RPM": [1400.0, 1410.0],
            "Load_Percent": [50.0, 51.0],
            "Pressure_bar": [5.5, 5.6],
            "Current_A": [12.0, 12.1],
            "OperatingHours": [4000.0, 4001.0],
            "MachineFailureNext24h": [0, 1],
        },
        columns=REQUIRED_COLUMNS,
    ).to_csv(csv_path, index=False)

    dataset = load_dataset(csv_path)

    assert dataset.columns.tolist() == REQUIRED_COLUMNS
    assert dataset["MachineId"].tolist() == ["M001", "M002"]
    assert pd.api.types.is_datetime64_any_dtype(dataset[TIMESTAMP_COLUMN])
    validate_dataset(dataset)


def test_load_dataset_rejects_missing_file(tmp_path: Path) -> None:
    """Loader should report a missing file instead of hiding the error."""
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_dataset(tmp_path / "missing.csv")


def test_default_configured_dataset_loads_and_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default settings should point to the supplied telemetry CSV."""
    monkeypatch.delenv("DATASET_PATH", raising=False)
    settings = Settings(_env_file=None)

    assert settings.dataset_path.name == DATASET_FILENAME
    if not settings.dataset_path.is_file():
        pytest.skip("The local telemetry CSV is not available.")

    dataset = load_dataset(settings.dataset_path)
    prepared = prepare_dataset(dataset, validation_size=0.2)
    summary = summarize_dataset(dataset)
    assert prepared.X_validation is not None
    assert prepared.y_validation is not None
    assert prepared.validation_start_timestamp is not None

    assert summary["machines"] == 100
    assert summary["records"] == len(dataset)
    target_counts = summary["target_distribution"]["MachineFailureNext24h"]
    assert sum(target_counts.values()) == len(dataset)
    assert summary["timestamp_range"] == {
        "start": dataset[TIMESTAMP_COLUMN].min().isoformat(),
        "end": dataset[TIMESTAMP_COLUMN].max().isoformat(),
    }

    train_mask = dataset[TIMESTAMP_COLUMN] < prepared.train_cutoff_timestamp
    validation_end = prepared.split_timestamp - prepared.gap
    validation_mask = (
        dataset[TIMESTAMP_COLUMN] >= prepared.validation_start_timestamp
    ) & (dataset[TIMESTAMP_COLUMN] < validation_end)
    test_mask = dataset[TIMESTAMP_COLUMN] >= prepared.split_timestamp
    train_machines = set(dataset.loc[train_mask, IDENTIFIER_COLUMNS[0]].unique())
    validation_machines = set(
        dataset.loc[validation_mask, IDENTIFIER_COLUMNS[0]].unique()
    )
    test_machines = set(dataset.loc[test_mask, IDENTIFIER_COLUMNS[0]].unique())

    assert train_machines == validation_machines == test_machines
    assert len(train_machines) == 100
    assert dataset.loc[train_mask, TIMESTAMP_COLUMN].max() < (
        dataset.loc[validation_mask, TIMESTAMP_COLUMN].min()
    )
    assert dataset.loc[validation_mask, TIMESTAMP_COLUMN].max() < (
        dataset.loc[test_mask, TIMESTAMP_COLUMN].min()
    )
    assert set(prepared.y_train.unique()) == {0, 1}
    assert set(prepared.y_validation.unique()) == {0, 1}
    assert set(prepared.y_test.unique()) == {0, 1}
    assert abs(prepared.y_train.mean() - prepared.y_test.mean()) < 0.01
    assert abs(prepared.y_validation.mean() - prepared.y_test.mean()) < 0.01
    assert prepared.purged_rows > 0
    assert prepared.X_train.columns.tolist() == NUMERIC_FEATURE_COLUMNS
    assert prepared.X_validation.columns.tolist() == NUMERIC_FEATURE_COLUMNS
    assert prepared.X_test.columns.tolist() == NUMERIC_FEATURE_COLUMNS
    assert sum(prepared.class_weight.values()) > 0
