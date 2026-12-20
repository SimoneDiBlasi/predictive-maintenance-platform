import pandas as pd
import pytest

from ml_service.datasets.constants import REQUIRED_COLUMNS
from ml_service.datasets.summary import summarize_dataset
from ml_service.types.dataset import DatasetSummary


@pytest.fixture
def valid_dataset() -> pd.DataFrame:
    """Create valid telemetry for two machines with shared timestamps."""
    return pd.DataFrame(
        {
            "MachineId": ["M001", "M001", "M002", "M002"],
            "Timestamp": pd.date_range(
                "2024-01-01",
                periods=2,
                freq="min",
            ).tolist()
            * 2,
            "Temperature_C": [70.0, 75.0, 80.0, 85.0],
            "Vibration_mm_s": [2.0, 2.5, 3.0, 3.5],
            "RotationalSpeed_RPM": [1400, 1500, 1600, 1700],
            "Load_Percent": [50.0, 60.0, 70.0, 80.0],
            "Pressure_bar": [5.0, 5.1, 5.2, 5.3],
            "Current_A": [12.0, 13.0, 14.0, 15.0],
            "OperatingHours": [4000.0, 4001.0, 4000.0, 4001.0],
            "MachineFailureNext24h": [0, 1, 0, 0],
        },
        columns=REQUIRED_COLUMNS,
    )


def test_summarize_dataset_returns_expected_structure(
    valid_dataset: pd.DataFrame,
) -> None:
    """Summary should contain all expected fields."""
    summary = summarize_dataset(valid_dataset)

    expected_keys = {
        "dataset_name",
        "records",
        "columns",
        "machines",
        "identifier_columns",
        "feature_columns",
        "target_columns",
        "target_distribution",
        "missing_values",
        "timestamp_range",
    }

    assert set(summary.keys()) == expected_keys
    assert isinstance(summary, dict)


def test_summarize_dataset_returns_correct_metadata(
    valid_dataset: pd.DataFrame,
) -> None:
    """Summary should report correct dataset metadata."""
    summary: DatasetSummary = summarize_dataset(valid_dataset)

    assert summary["dataset_name"] == "Machine Telemetry (100 Machines)"
    assert summary["records"] == 4
    assert summary["columns"] == 10
    assert summary["machines"] == 2


def test_summarize_dataset_returns_target_distribution(
    valid_dataset: pd.DataFrame,
) -> None:
    """Summary should report the target distribution."""
    summary = summarize_dataset(valid_dataset)

    assert summary["target_distribution"] == {
        "MachineFailureNext24h": {
            0: 3,
            1: 1,
        }
    }


def test_summarize_dataset_returns_timestamp_range(
    valid_dataset: pd.DataFrame,
) -> None:
    """Summary should report the dataset timestamp range."""
    summary = summarize_dataset(valid_dataset)

    assert summary["timestamp_range"] == {
        "start": "2024-01-01T00:00:00",
        "end": "2024-01-01T00:01:00",
    }


def test_summarize_dataset_returns_missing_values(
    valid_dataset: pd.DataFrame,
) -> None:
    """Summary should report missing values for every column."""
    valid_dataset.loc[0, "Load_Percent"] = None

    summary = summarize_dataset(valid_dataset)

    assert summary["missing_values"]["Load_Percent"] == 1
    assert sum(summary["missing_values"].values()) == 1


def test_summarize_dataset_does_not_modify_input(
    valid_dataset: pd.DataFrame,
) -> None:
    """Generating a summary should not modify the dataset."""
    original_dataset = valid_dataset.copy(deep=True)

    summarize_dataset(valid_dataset)

    pd.testing.assert_frame_equal(
        valid_dataset,
        original_dataset,
    )
