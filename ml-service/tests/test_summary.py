
import pandas as pd
import pytest

from ml_service.datasets.constants import REQUIRED_COLUMNS
from ml_service.datasets.summary import summarize_dataset
from ml_service.types.dataset import DatasetSummary


@pytest.fixture
def valid_dataset() -> pd.DataFrame:
    """
    Create a valid AI4I 2020 dataset for testing.
    """
    data = {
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

    return pd.DataFrame(data, columns=REQUIRED_COLUMNS)


def test_summarize_dataset_returns_expected_structure(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    The summary should contain all expected fields.
    """
    summary = summarize_dataset(valid_dataset)

    expected_keys = {
        "dataset_name",
        "records",
        "columns",
        "identifier_columns",
        "feature_columns",
        "target_columns",
        "product_type_distribution",
        "target_distribution",
        "missing_values",
    }

    assert set(summary.keys()) == expected_keys
    assert isinstance(summary, dict)


def test_summarize_dataset_returns_correct_metadata(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    The summary should report the correct dataset metadata.
    """
    summary: DatasetSummary = summarize_dataset(valid_dataset)

    assert summary["dataset_name"] == (
        "AI4I 2020 Predictive Maintenance"
    )
    assert summary["records"] == 3
    assert summary["columns"] == 14


def test_summarize_dataset_returns_product_type_distribution(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    The summary should report the distribution of product types.
    """
    summary = summarize_dataset(valid_dataset)

    assert summary["product_type_distribution"] == {
        "H": 1,
        "L": 1,
        "M": 1,
    }


@pytest.mark.parametrize(
    ("target", "expected_distribution"),
    [
        ("Machine failure", {0: 2, 1: 1}),
        ("TWF", {0: 2, 1: 1}),
        ("HDF", {0: 3, 1: 0}),
        ("PWF", {0: 3, 1: 0}),
        ("OSF", {0: 3, 1: 0}),
        ("RNF", {0: 3, 1: 0}),
    ],
)
def test_summarize_dataset_returns_target_distribution(
    valid_dataset: pd.DataFrame,
    target: str,
    expected_distribution: dict[int, int],
) -> None:
    """
    The summary should report the distribution of each target.
    """
    summary = summarize_dataset(valid_dataset)

    assert summary["target_distribution"][target] == (
        expected_distribution
    )


def test_summarize_dataset_returns_missing_values(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    The summary should report missing values for every column.
    """
    valid_dataset.loc[0, "Torque [Nm]"] = None

    summary = summarize_dataset(valid_dataset)

    assert summary["missing_values"]["Torque [Nm]"] == 1
    assert sum(summary["missing_values"].values()) == 1


def test_summarize_dataset_does_not_modify_input(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    Generating a summary should not modify the original dataset.
    """
    original_dataset = valid_dataset.copy(deep=True)

    summarize_dataset(valid_dataset)

    pd.testing.assert_frame_equal(
        valid_dataset,
        original_dataset,
    )
