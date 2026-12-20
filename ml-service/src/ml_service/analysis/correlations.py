import pandas as pd

from ml_service.datasets.constants import (
    NUMERIC_FEATURE_COLUMNS,
    TARGET_COLUMNS,
)


def calculate_feature_correlations(
    dataset: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate Pearson correlations between numerical input features.

    Args:
        dataset: Validated predictive maintenance dataset.

    Returns:
        Correlation matrix between numerical input features.
    """
    return dataset[NUMERIC_FEATURE_COLUMNS].corr(
        method="pearson"
    )


def calculate_feature_target_correlations(
    dataset: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate Pearson correlations between numerical features and targets.

    Args:
        dataset: Validated predictive maintenance dataset.

    Returns:
        Correlation matrix between numerical features and targets.
    """
    combined_dataset = dataset[
        [*NUMERIC_FEATURE_COLUMNS, *TARGET_COLUMNS]
    ]

    correlations = combined_dataset.corr(method="pearson")

    return correlations.loc[
        NUMERIC_FEATURE_COLUMNS,
        TARGET_COLUMNS,
    ]
