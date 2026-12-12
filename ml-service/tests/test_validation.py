
import numpy as np
import pandas as pd
import pytest

from ml_service.datasets.constants import (
    FEATURE_COLUMNS,
    REQUIRED_COLUMNS,
    TARGET_COLUMNS,
)
from ml_service.datasets.validation import validate_dataset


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
        "Machine failure": [0, 0, 0],
        "TWF": [0, 0, 0],
        "HDF": [0, 0, 0],
        "PWF": [0, 0, 0],
        "OSF": [0, 0, 0],
        "RNF": [0, 0, 0],
    }

    return pd.DataFrame(data, columns=REQUIRED_COLUMNS)


def test_validate_dataset_accepts_valid_dataset(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    A dataset with the expected schema and values should be accepted.
    """
    validate_dataset(valid_dataset)


def test_validate_dataset_rejects_non_dataframe() -> None:
    """
    The input must be a pandas DataFrame.
    """
    with pytest.raises(TypeError, match="Expected pandas.DataFrame"):
        validate_dataset([1, 2, 3])


def test_validate_dataset_rejects_empty_dataset(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    An empty dataset should be rejected.
    """
    empty_dataset = valid_dataset.iloc[0:0]

    with pytest.raises(ValueError, match="dataset is empty"):
        validate_dataset(empty_dataset)


def test_validate_dataset_rejects_missing_columns(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    All required columns must be present.
    """
    dataset = valid_dataset.drop(columns=["Torque [Nm]"])

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_dataset(dataset)


def test_validate_dataset_rejects_unexpected_columns(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    Columns outside the expected schema should be rejected.
    """
    dataset = valid_dataset.copy()
    dataset["Unexpected column"] = [1, 2, 3]

    with pytest.raises(ValueError, match="Unexpected columns"):
        validate_dataset(dataset)


def test_validate_dataset_rejects_missing_values(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    Required columns must not contain missing values.
    """
    dataset = valid_dataset.copy()
    dataset.loc[0, "Torque [Nm]"] = np.nan

    with pytest.raises(ValueError, match="missing value"):
        validate_dataset(dataset)


def test_validate_dataset_rejects_duplicate_udi(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    UDI values must be unique.
    """
    dataset = valid_dataset.copy()
    dataset.loc[1, "UDI"] = dataset.loc[0, "UDI"]

    with pytest.raises(ValueError, match="duplicate identifiers"):
        validate_dataset(dataset)


def test_validate_dataset_allows_duplicate_product_ids(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    Product IDs are not required to be unique.
    """
    dataset = valid_dataset.copy()
    dataset.loc[1, "Product ID"] = dataset.loc[0, "Product ID"]

    validate_dataset(dataset)


def test_validate_dataset_rejects_invalid_product_types(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    Product types must be L, M or H.
    """
    dataset = valid_dataset.copy()
    dataset.loc[0, "Type"] = "X"

    with pytest.raises(ValueError, match="unsupported product types"):
        validate_dataset(dataset)


@pytest.mark.parametrize(
    "column",
    FEATURE_COLUMNS[1:],
)
def test_validate_dataset_rejects_non_numeric_features(
    valid_dataset: pd.DataFrame,
    column: str,
) -> None:
    """
    Numeric feature columns must contain numeric values.
    """
    dataset = valid_dataset.copy()
    dataset[column] = "invalid"

    with pytest.raises(ValueError, match="must contain numeric values"):
        validate_dataset(dataset)


@pytest.mark.parametrize(
    "column",
    TARGET_COLUMNS,
)
def test_validate_dataset_rejects_non_numeric_targets(
    valid_dataset: pd.DataFrame,
    column: str,
) -> None:
    """
    Target columns must contain numeric values.
    """
    dataset = valid_dataset.copy()
    dataset[column] = "invalid"

    with pytest.raises(ValueError, match="must contain numeric values"):
        validate_dataset(dataset)


@pytest.mark.parametrize(
    "column",
    FEATURE_COLUMNS[1:],
)
def test_validate_dataset_rejects_infinite_numeric_values(
    valid_dataset: pd.DataFrame,
    column: str,
) -> None:
    """
    Numeric feature columns must not contain infinite values.
    """
    dataset = valid_dataset.copy()

    dataset[column] = dataset[column].astype("float64")
    dataset.loc[0, column] = np.inf

    with pytest.raises(ValueError, match="non-finite value"):
        validate_dataset(dataset)


@pytest.mark.parametrize(
    "column",
    TARGET_COLUMNS,
)
def test_validate_dataset_rejects_invalid_target_values(
    valid_dataset: pd.DataFrame,
    column: str,
) -> None:
    """
    Binary targets must contain only 0 or 1.
    """
    dataset = valid_dataset.copy()
    dataset.loc[0, column] = 2

    with pytest.raises(ValueError, match="invalid values"):
        validate_dataset(dataset)


def test_validate_dataset_reports_multiple_errors(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    Validation should report multiple errors in a single exception.
    """
    dataset = valid_dataset.copy()
    dataset.loc[0, "Torque [Nm]"] = np.nan
    dataset.loc[1, "Type"] = "X"
    dataset.loc[2, "TWF"] = 2

    with pytest.raises(ValueError) as exc_info:
        validate_dataset(dataset)

    error_message = str(exc_info.value)

    assert "missing value" in error_message
    assert "unsupported product types" in error_message
    assert "invalid values" in error_message
