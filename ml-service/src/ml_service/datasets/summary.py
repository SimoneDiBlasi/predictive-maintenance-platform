import pandas as pd

from ml_service.datasets.constants import (
    DATASET_NAME,
    FEATURE_COLUMNS,
    IDENTIFIER_COLUMNS,
    TARGET_COLUMNS,
    TIMESTAMP_COLUMN,
)
from ml_service.types.dataset import DatasetSummary


def summarize_dataset(dataset: pd.DataFrame) -> DatasetSummary:
    """
    Generate a summary of the predictive maintenance dataset.

    Args:
        dataset: Validated predictive maintenance dataset.

    Returns:
        Structured summary containing dataset metadata
        and value distributions.
    """
    target_distribution: dict[str, dict[int, int]] = {
        column: (dataset[column].value_counts().reindex([0, 1], fill_value=0).to_dict())
        for column in TARGET_COLUMNS
    }

    missing_values: dict[str, int] = dataset.isnull().sum().to_dict()

    timestamps = pd.to_datetime(dataset[TIMESTAMP_COLUMN])

    return {
        "dataset_name": DATASET_NAME,
        "records": len(dataset),
        "columns": len(dataset.columns),
        "machines": int(dataset[IDENTIFIER_COLUMNS].drop_duplicates().shape[0]),
        "identifier_columns": list(IDENTIFIER_COLUMNS),
        "feature_columns": list(FEATURE_COLUMNS),
        "target_columns": list(TARGET_COLUMNS),
        "target_distribution": target_distribution,
        "missing_values": missing_values,
        "timestamp_range": {
            "start": timestamps.min().isoformat(),
            "end": timestamps.max().isoformat(),
        },
    }
