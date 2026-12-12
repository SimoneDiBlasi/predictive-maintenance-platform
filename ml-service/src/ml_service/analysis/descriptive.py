import pandas as pd

from ml_service.datasets.constants import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
)


def describe_features(dataset: pd.DataFrame) -> pd.DataFrame:
    """
    Generate descriptive statistics for the dataset features.

    Args:
        dataset: Validated AI4I 2020 dataset.

    Returns:
        DataFrame containing descriptive statistics for each feature.
    """
    return dataset[FEATURE_COLUMNS].describe(
        include="all"
    ).T


def describe_targets(dataset: pd.DataFrame) -> pd.DataFrame:
    """
    Generate descriptive statistics for the dataset targets.

    Args:
        dataset: Validated AI4I 2020 dataset.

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
