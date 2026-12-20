import pandas as pd

from ml_service.datasets.constants import (
    NUMERIC_FEATURE_COLUMNS,
    TARGET_COLUMNS,
    TIMESTAMP_COLUMN,
)


def describe_features(dataset: pd.DataFrame) -> pd.DataFrame:
    """
    Generate descriptive statistics for numerical dataset features.

    Args:
        dataset: Validated predictive maintenance dataset.

    Returns:
        DataFrame containing descriptive statistics for each feature.
    """
    return dataset[NUMERIC_FEATURE_COLUMNS].describe().T


def describe_targets(dataset: pd.DataFrame) -> pd.DataFrame:
    """
    Generate descriptive statistics for target variables.

    Args:
        dataset: Validated predictive maintenance dataset.

    Returns:
        DataFrame containing positive and negative counts and rates.
    """
    total_records = len(dataset)

    target_statistics = {}

    for target in TARGET_COLUMNS:
        positive_count = int(dataset[target].sum())
        negative_count = total_records - positive_count

        target_statistics[target] = {
            "positive_count": positive_count,
            "negative_count": negative_count,
            "positive_rate": positive_count / total_records,
            "negative_rate": negative_count / total_records,
        }

    return pd.DataFrame.from_dict(
        target_statistics,
        orient="index",
    )


def describe_timestamps(dataset: pd.DataFrame) -> dict[str, str]:
    """
    Generate descriptive information about dataset timestamps.

    Args:
        dataset: Validated predictive maintenance dataset.

    Returns:
        Dictionary containing timestamp range and sampling information.
    """
    timestamps = pd.to_datetime(dataset[TIMESTAMP_COLUMN])

    differences = timestamps.diff().dropna()

    return {
        "start": timestamps.min().isoformat(),
        "end": timestamps.max().isoformat(),
        "sampling_interval": str(differences.mode().iloc[0]),
    }
