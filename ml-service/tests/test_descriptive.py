
import pandas as pd
import pytest

from ml_service.analysis.descriptive import (
    describe_features,
    describe_targets,
)
from ml_service.datasets.constants import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
)


@pytest.fixture
def valid_dataset() -> pd.DataFrame:
    """
    Create a valid AI4I 2020 dataset for testing.
    """
    return pd.DataFrame(
        {
            "UDI": [1, 2, 3],
            "Product ID": ["L47181", "M14860", "H29424"],
            "Type": ["L", "M", "H"],
            "Air temperature [K]": [298.1, 298.2, 298.3],
            "Process temperature [K]": [308.6, 308.7, 308.8],
            "Rotational speed [rpm]": [1551, 1408, 1498],
            "Torque [Nm]": [42.8, 46.3, 45.0],
            "Tool wear [min]": [0, 3, 5],
            "Machine failure": [0, 1, 0],
            "TWF": [0, 1, 0],
            "HDF": [0, 0, 0],
            "PWF": [0, 0, 0],
            "OSF": [0, 0, 0],
            "RNF": [0, 0, 0],
        }
    )


def test_describe_features_returns_expected_columns(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    Feature statistics should include all model input features.
    """
    result = describe_features(valid_dataset)

    assert result.index.tolist() == FEATURE_COLUMNS
    assert "mean" in result.columns
    assert "std" in result.columns
    assert "min" in result.columns
    assert "max" in result.columns


def test_describe_features_includes_categorical_statistics(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    Categorical features should include categorical statistics.
    """
    result = describe_features(valid_dataset)

    assert result.loc["Type", "unique"] == 3
    assert result.loc["Type", "top"] in ["L", "M", "H"]


def test_describe_features_does_not_modify_input(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    Generating feature statistics should not modify the dataset.
    """
    original_dataset = valid_dataset.copy(deep=True)

    describe_features(valid_dataset)

    pd.testing.assert_frame_equal(
        valid_dataset,
        original_dataset,
    )


def test_describe_targets_returns_all_targets(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    Target statistics should include all six failure targets.
    """
    result = describe_targets(valid_dataset)

    assert result.index.tolist() == TARGET_COLUMNS
    assert result.columns.tolist() == [
        "positive_count",
        "negative_count",
        "positive_rate",
        "negative_rate",
    ]


@pytest.mark.parametrize(
    ("target", "positive_count", "negative_count"),
    [
        ("Machine failure", 1, 2),
        ("TWF", 1, 2),
        ("HDF", 0, 3),
        ("PWF", 0, 3),
        ("OSF", 0, 3),
        ("RNF", 0, 3),
    ],
)
def test_describe_targets_returns_correct_distribution(
    valid_dataset: pd.DataFrame,
    target: str,
    positive_count: int,
    negative_count: int,
) -> None:
    """
    Target statistics should report correct positive and negative counts.
    """
    result = describe_targets(valid_dataset)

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
    """
    Generating target statistics should not modify the dataset.
    """
    original_dataset = valid_dataset.copy(deep=True)

    describe_targets(valid_dataset)

    pd.testing.assert_frame_equal(
        valid_dataset,
        original_dataset,
    )
