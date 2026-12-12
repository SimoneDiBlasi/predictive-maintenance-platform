
import pandas as pd
import pytest

from ml_service.analysis.correlations import (
    calculate_feature_correlations,
    calculate_feature_target_correlations,
)
from ml_service.datasets.constants import TARGET_COLUMNS


@pytest.fixture
def valid_dataset() -> pd.DataFrame:
    """
    Create a valid AI4I 2020 dataset for testing.
    """
    return pd.DataFrame(
        {
            "UDI": [1, 2, 3, 4],
            "Product ID": ["L47181", "M14860", "H29424", "L47182"],
            "Type": ["L", "M", "H", "L"],
            "Air temperature [K]": [298.1, 298.2, 298.3, 298.4],
            "Process temperature [K]": [308.6, 308.7, 308.8, 308.9],
            "Rotational speed [rpm]": [1551, 1408, 1498, 1600],
            "Torque [Nm]": [42.8, 46.3, 45.0, 40.0],
            "Tool wear [min]": [0, 3, 5, 10],
            "Machine failure": [0, 1, 0, 1],
            "TWF": [0, 1, 0, 1],
            "HDF": [0, 0, 0, 0],
            "PWF": [0, 0, 0, 0],
            "OSF": [0, 0, 0, 0],
            "RNF": [0, 0, 0, 0],
        }
    )


def test_calculate_feature_correlations_returns_expected_matrix(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    Feature correlations should include numeric and encoded categorical features.
    """
    result = calculate_feature_correlations(valid_dataset)

    expected_columns = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Type_H",
        "Type_L",
        "Type_M",
    ]

    assert result.index.tolist() == expected_columns
    assert result.columns.tolist() == expected_columns


def test_calculate_feature_correlations_returns_symmetric_matrix(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    Feature correlation matrix should be symmetric.
    """
    result = calculate_feature_correlations(valid_dataset)

    pd.testing.assert_frame_equal(
        result,
        result.T,
    )


def test_calculate_feature_correlations_has_unit_diagonal(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    Each feature should have a correlation of 1 with itself.
    """
    result = calculate_feature_correlations(valid_dataset)

    for column in result.columns:
        if result[column].std() > 0:
            assert result.loc[column, column] == pytest.approx(1.0)


def test_calculate_feature_target_correlations_returns_expected_shape(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    Feature-target correlations should contain all six targets.
    """
    result = calculate_feature_target_correlations(valid_dataset)

    assert result.columns.tolist() == TARGET_COLUMNS
    assert result.shape[1] == len(TARGET_COLUMNS)
    assert result.shape[0] == 8


def test_calculate_feature_target_correlations_returns_numeric_values(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    Feature-target correlations should contain numeric values.
    """
    result = calculate_feature_target_correlations(valid_dataset)

    assert all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in result.dtypes
    )


def test_calculate_correlations_does_not_modify_input(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    Correlation analysis should not modify the original dataset.
    """
    original_dataset = valid_dataset.copy(deep=True)

    calculate_feature_correlations(valid_dataset)
    calculate_feature_target_correlations(valid_dataset)

    pd.testing.assert_frame_equal(
        valid_dataset,
        original_dataset,
    )
