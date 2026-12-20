import pandas as pd
import pytest

from ml_service.analysis.descriptive import (
    describe_features,
    describe_targets,
    describe_timestamps,
)
from ml_service.datasets.constants import (
    NUMERIC_FEATURE_COLUMNS,
    TARGET_COLUMNS,
)


@pytest.fixture
def valid_dataset() -> pd.DataFrame:
    """Create a valid synthetic predictive maintenance dataset."""
    return pd.DataFrame(
        {
            "Timestamp": pd.date_range(
                "2024-01-01",
                periods=3,
                freq="min",
            ),
            "Temperature_C": [70.0, 75.0, 80.0],
            "Vibration_mm_s": [2.0, 2.5, 3.0],
            "RotationalSpeed_RPM": [1400, 1500, 1600],
            "Load_Percent": [50.0, 60.0, 70.0],
            "Pressure_bar": [5.0, 5.1, 5.2],
            "Current_A": [12.0, 13.0, 14.0],
            "OperatingHours": [4000.0, 4000.02, 4000.03],
            "MachineFailureNext24h": [0, 1, 0],
        }
    )


def test_describe_features_returns_expected_columns(
    valid_dataset: pd.DataFrame,
) -> None:
    """Feature statistics should include all numerical features."""
    result = describe_features(valid_dataset)

    assert result.index.tolist() == NUMERIC_FEATURE_COLUMNS
    assert "mean" in result.columns
    assert "std" in result.columns
    assert "min" in result.columns
    assert "max" in result.columns


def test_describe_features_does_not_modify_input(
    valid_dataset: pd.DataFrame,
) -> None:
    """Feature statistics should not modify the dataset."""
    original_dataset = valid_dataset.copy(deep=True)

    describe_features(valid_dataset)

    pd.testing.assert_frame_equal(
        valid_dataset,
        original_dataset,
    )


def test_describe_targets_returns_all_targets(
    valid_dataset: pd.DataFrame,
) -> None:
    """Target statistics should include all target columns."""
    result = describe_targets(valid_dataset)

    assert result.index.tolist() == TARGET_COLUMNS
    assert result.columns.tolist() == [
        "positive_count",
        "negative_count",
        "positive_rate",
        "negative_rate",
    ]


@pytest.mark.parametrize(
    ("positive_count", "negative_count"),
    [
        (1, 2),
    ],
)
def test_describe_targets_returns_correct_distribution(
    valid_dataset: pd.DataFrame,
    positive_count: int,
    negative_count: int,
) -> None:
    """Target statistics should report correct class counts."""
    result = describe_targets(valid_dataset)

    target = TARGET_COLUMNS[0]

    assert result.loc[target, "positive_count"] == positive_count
    assert result.loc[target, "negative_count"] == negative_count

    assert result.loc[target, "positive_rate"] == pytest.approx(
        positive_count / len(valid_dataset)
    )

    assert result.loc[target, "negative_rate"] == pytest.approx(
        negative_count / len(valid_dataset)
    )


def test_describe_targets_does_not_modify_input(
    valid_dataset: pd.DataFrame,
) -> None:
    """Target statistics should not modify the dataset."""
    original_dataset = valid_dataset.copy(deep=True)

    describe_targets(valid_dataset)

    pd.testing.assert_frame_equal(
        valid_dataset,
        original_dataset,
    )


def test_describe_timestamps_returns_expected_range(
    valid_dataset: pd.DataFrame,
) -> None:
    """Timestamp summary should report range and sampling interval."""
    result = describe_timestamps(valid_dataset)

    assert result["start"] == "2024-01-01T00:00:00"
    assert result["end"] == "2024-01-01T00:02:00"
    assert result["sampling_interval"] == "0 days 00:01:00"
