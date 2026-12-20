from pathlib import Path

import pandas as pd

from ml_service.datasets.constants import (
    IDENTIFIER_COLUMNS,
    TIMESTAMP_COLUMN,
)


def load_dataset(file_path: Path) -> pd.DataFrame:
    """
    Load the machine telemetry dataset from a CSV file.

    Args:
        file_path: Path to the CSV dataset.

    Returns:
        Dataset as a pandas DataFrame.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
    """
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    return pd.read_csv(
        file_path,
        dtype={column: "string" for column in IDENTIFIER_COLUMNS},
        parse_dates=[TIMESTAMP_COLUMN],
    )
