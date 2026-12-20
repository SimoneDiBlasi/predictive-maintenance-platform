import pandas as pd
import pytest

from ml_service.analysis.correlations import (
    calculate_feature_correlations,
    calculate_feature_target_correlations,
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
                periods=4,
                freq="min",
            ),
            "Temperature_C": [70.0, 75.0, 80.0, 85.0],
            "Vibration_mm_s": [2.0, 2.5, 3.0, 3.5],
            "RotationalSpeed_RPM": [1400, 1500, 1600, 1700],
            "Load_Percent": [50.0, 60.0, 70.0, 80.0],
            "Pressure_bar": [5.0, 5.1, 5.2, 5.3],
            "Current_A": [12.0, 13.0, 14.0, 15.0],
            "OperatingHours": [4000.0, 4000.02, 4000.03, 4000.05],
            "MachineFailureNext24h": [0, 0, 1, 1],
        }
    )


def test_calculate_feature_correlations_returns_expected_matrix(
    valid_dataset: pd.DataFrame,
) -> None:
    """Feature correlations should include all numerical features."""
    result = calculate_feature_correlations(valid_dataset)

    assert result.index.tolist() == NUMERIC_FEATURE_COLUMNS
    assert result.columns.tolist() == NUMERIC_FEATURE_COLUMNS


def test_calculate_feature_correlations_returns_symmetric_matrix(
    valid_dataset: pd.DataFrame,
) -> None:
    """Feature correlation matrix should be symmetric."""
    result = calculate_feature_correlations(valid_dataset)

    pd.testing.assert_frame_equal(result, result.T)


def test_calculate_feature_correlations_has_unit_diagonal(
    valid_dataset: pd.DataFrame,
) -> None:
    """Each non-constant feature should correlate perfectly with itself."""
    result = calculate_feature_correlations(valid_dataset)

    for column in result.columns:
        if result[column].std() > 0:
            assert result.loc[column, column] == pytest.approx(1.0)


def test_calculate_feature_target_correlations_returns_expected_shape(
    valid_dataset: pd.DataFrame,
) -> None:
    """Feature-target correlations should contain the expected target."""
    result = calculate_feature_target_correlations(valid_dataset)

    assert result.columns.tolist() == TARGET_COLUMNS
    assert result.shape == (
        len(NUMERIC_FEATURE_COLUMNS),
        len(TARGET_COLUMNS),
    )


def test_calculate_feature_target_correlations_returns_numeric_values(
    valid_dataset: pd.DataFrame,
) -> None:
    """Feature-target correlations should contain numeric values."""
    result = calculate_feature_target_correlations(valid_dataset)

    assert all(pd.api.types.is_numeric_dtype(dtype) for dtype in result.dtypes)


def test_calculate_correlations_does_not_modify_input(
    valid_dataset: pd.DataFrame,
) -> None:
    """Correlation analysis should not modify the original dataset."""
    original_dataset = valid_dataset.copy(deep=True)

    calculate_feature_correlations(valid_dataset)
    calculate_feature_target_correlations(valid_dataset)

    pd.testing.assert_frame_equal(
        valid_dataset,
        original_dataset,
    )
