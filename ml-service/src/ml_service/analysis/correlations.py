
import pandas as pd

from ml_service.datasets.constants import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
)


def _encode_categorical_features(dataset: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical features using one-hot encoding.

    Args:
        dataset: Dataset containing the model input features.

    Returns:
        DataFrame with categorical features encoded.
    """
    return pd.get_dummies(
        dataset[FEATURE_COLUMNS],
        columns=["Type"],
        dtype=int,
    )


def calculate_feature_correlations(
    dataset: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate Pearson correlations between input features.

    Args:
        dataset: Validated AI4I 2020 dataset.

    Returns:
        Correlation matrix between encoded input features.
    """
    encoded_features = _encode_categorical_features(dataset)

    return encoded_features.corr(method="pearson")


def calculate_feature_target_correlations(
    dataset: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate Pearson correlations between input features and targets.

    Args:
        dataset: Validated AI4I 2020 dataset.

    Returns:
        Correlation matrix between input features and target variables.
    """
    encoded_features = _encode_categorical_features(dataset)

    combined_dataset = pd.concat(
        [encoded_features, dataset[TARGET_COLUMNS]],
        axis=1,
    )

    return combined_dataset.corr(method="pearson").loc[
        encoded_features.columns,
        TARGET_COLUMNS,
    ]
