import numpy as np
import pandas as pd
import pytest

from ml_service.datasets.constants import REQUIRED_COLUMNS
from ml_service.datasets.validation import validate_dataset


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
            "MachineFailureNext24h": [0, 0, 1, 0],
        },
        columns=REQUIRED_COLUMNS,
    )


def test_validate_dataset_accepts_valid_dataset(
    valid_dataset: pd.DataFrame,
) -> None:
    """Dataset with expected schema and values should be accepted."""
    validate_dataset(valid_dataset)


def test_validate_dataset_rejects_non_dataframe() -> None:
    """Input must be a pandas DataFrame."""
    with pytest.raises(TypeError, match="Expected pandas.DataFrame"):
        validate_dataset([1, 2, 3])


def test_validate_dataset_rejects_empty_dataset(
    valid_dataset: pd.DataFrame,
) -> None:
    """An empty dataset should be rejected."""
    empty_dataset = valid_dataset.iloc[0:0]

    with pytest.raises(ValueError, match="dataset is empty"):
        validate_dataset(empty_dataset)


def test_validate_dataset_rejects_missing_columns(
    valid_dataset: pd.DataFrame,
) -> None:
    """All required columns must be present."""
    dataset = valid_dataset.drop(columns=["Load_Percent"])

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_dataset(dataset)


def test_validate_dataset_rejects_unexpected_columns(
    valid_dataset: pd.DataFrame,
) -> None:
    """Columns outside the expected schema should be rejected."""
    dataset = valid_dataset.copy()
    dataset["Unexpected column"] = [1, 2, 3, 4]

    with pytest.raises(ValueError, match="Unexpected columns"):
        validate_dataset(dataset)


@pytest.mark.parametrize(
    "column",
    REQUIRED_COLUMNS,
)
def test_validate_dataset_rejects_missing_values(
    valid_dataset: pd.DataFrame,
    column: str,
) -> None:
    """Required columns must not contain missing values."""
    dataset = valid_dataset.copy()
    dataset.loc[0, column] = None

    with pytest.raises(ValueError, match="missing value"):
        validate_dataset(dataset)


def test_validate_dataset_rejects_invalid_timestamps(
    valid_dataset: pd.DataFrame,
) -> None:
    """Timestamp column must contain valid datetime values."""
    dataset = valid_dataset.copy()
    dataset["Timestamp"] = [
        "2024-01-01",
        "invalid",
        "2024-01-03",
        "2024-01-04",
    ]

    with pytest.raises(ValueError, match="invalid timestamp"):
        validate_dataset(dataset)


def test_validate_dataset_rejects_duplicate_timestamps(
    valid_dataset: pd.DataFrame,
) -> None:
    """Timestamp values must be unique."""
    dataset = valid_dataset.copy()
    dataset.loc[1, "Timestamp"] = dataset.loc[0, "Timestamp"]

    with pytest.raises(ValueError, match="duplicate timestamp"):
        validate_dataset(dataset)


def test_validate_dataset_rejects_unsorted_timestamps(
    valid_dataset: pd.DataFrame,
) -> None:
    """Timestamp values must be chronologically ordered."""
    dataset = valid_dataset.copy()
    dataset.loc[1, "Timestamp"] = dataset.loc[0, "Timestamp"] - pd.Timedelta(minutes=1)

    with pytest.raises(ValueError, match="ascending chronological order"):
        validate_dataset(dataset)


@pytest.mark.parametrize(
    "column",
    [
        "Temperature_C",
        "Vibration_mm_s",
        "RotationalSpeed_RPM",
        "Load_Percent",
        "Pressure_bar",
        "Current_A",
        "OperatingHours",
    ],
)
def test_validate_dataset_rejects_non_numeric_features(
    valid_dataset: pd.DataFrame,
    column: str,
) -> None:
    """Numerical feature columns must contain numeric values."""
    dataset = valid_dataset.copy()
    dataset[column] = "invalid"

    with pytest.raises(ValueError, match="must contain numeric values"):
        validate_dataset(dataset)


def test_validate_dataset_rejects_non_numeric_target(
    valid_dataset: pd.DataFrame,
) -> None:
    """Target column must contain numeric values."""
    dataset = valid_dataset.copy()
    dataset["MachineFailureNext24h"] = "invalid"

    with pytest.raises(ValueError, match="must contain numeric values"):
        validate_dataset(dataset)


@pytest.mark.parametrize(
    "column",
    [
        "Temperature_C",
        "Vibration_mm_s",
        "RotationalSpeed_RPM",
        "Load_Percent",
        "Pressure_bar",
        "Current_A",
        "OperatingHours",
    ],
)
def test_validate_dataset_rejects_infinite_numeric_values(
    valid_dataset: pd.DataFrame,
    column: str,
) -> None:
    """Numerical feature columns must not contain infinite values."""
    dataset = valid_dataset.copy()
    dataset[column] = dataset[column].astype("float64")
    dataset.loc[0, column] = np.inf

    with pytest.raises(ValueError, match="non-finite value"):
        validate_dataset(dataset)


def test_validate_dataset_rejects_invalid_target_values(
    valid_dataset: pd.DataFrame,
) -> None:
    """Binary target must contain only 0 or 1."""
    dataset = valid_dataset.copy()
    dataset.loc[0, "MachineFailureNext24h"] = 2

    with pytest.raises(ValueError, match="invalid values"):
        validate_dataset(dataset)


def test_validate_dataset_reports_multiple_errors(
    valid_dataset: pd.DataFrame,
) -> None:
    """Validation should report multiple errors in one exception."""
    dataset = valid_dataset.copy()
    dataset.loc[0, "Load_Percent"] = np.nan
    dataset["Timestamp"] = dataset["Timestamp"].astype(object)
    dataset.loc[1, "Timestamp"] = "invalid"
    dataset.loc[2, "MachineFailureNext24h"] = 2

    with pytest.raises(ValueError) as exc_info:
        validate_dataset(dataset)

    error_message = str(exc_info.value)

    assert "missing value" in error_message
    assert "invalid timestamp" in error_message
    assert "invalid values" in error_message
