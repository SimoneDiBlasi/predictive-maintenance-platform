
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from ml_service.analysis.correlations import (
    calculate_feature_correlations,
    calculate_feature_target_correlations,
)
from ml_service.datasets.constants import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
)


def plot_feature_distributions(dataset: pd.DataFrame) -> Figure:
    """
    Plot distributions of numerical and categorical input features.

    Args:
        dataset: Validated AI4I 2020 dataset.

    Returns:
        Figure containing feature distribution plots.
    """
    figure, axes = plt.subplots(
        nrows=3,
        ncols=2,
        figsize=(14, 12),
    )

    axes = axes.flatten()

    for index, feature in enumerate(FEATURE_COLUMNS):
        axis = axes[index]

        if feature == "Type":
            sns.countplot(
                data=dataset,
                x=feature,
                order=sorted(dataset[feature].unique()),
                ax=axis,
            )
            axis.set_ylabel("Count")
        else:
            sns.histplot(
                data=dataset,
                x=feature,
                kde=True,
                ax=axis,
            )
            axis.set_ylabel("Frequency")

        axis.set_title(f"Distribution of {feature}")
        axis.set_xlabel(feature)

    figure.tight_layout()

    return figure


def plot_target_distributions(dataset: pd.DataFrame) -> Figure:
    """
    Plot positive and negative class distributions for all targets.

    Args:
        dataset: Validated AI4I 2020 dataset.

    Returns:
        Figure containing target distribution plots.
    """
    figure, axes = plt.subplots(
        nrows=3,
        ncols=2,
        figsize=(14, 12),
    )

    axes = axes.flatten()

    for index, target in enumerate(TARGET_COLUMNS):
        axis = axes[index]

        distribution = (
            dataset[target]
            .value_counts()
            .reindex([0, 1], fill_value=0)
        )

        axis.bar(
            ["No failure", "Failure"],
            distribution.values,
        )

        axis.set_title(f"Distribution of {target}")
        axis.set_ylabel("Number of records")

        for bar in axis.patches:
            axis.annotate(
                str(int(bar.get_height())),
                (
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                ),
                ha="center",
                va="bottom",
            )

    figure.tight_layout()

    return figure


def plot_correlation_heatmap(
    dataset: pd.DataFrame,
    include_targets: bool = False,
) -> Figure:
    """
    Plot a heatmap of feature correlations or feature-target correlations.

    Args:
        dataset: Validated AI4I 2020 dataset.
        include_targets: Whether to include correlations with target variables.

    Returns:
        Figure containing the correlation heatmap.
    """
    if include_targets:
        correlations = calculate_feature_target_correlations(dataset)
        title = "Feature-Target Correlations"
    else:
        correlations = calculate_feature_correlations(dataset)
        title = "Feature Correlations"

    figure, axis = plt.subplots(
        figsize=(12, 8),
    )

    sns.heatmap(
        correlations,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        ax=axis,
    )

    axis.set_title(title)

    figure.tight_layout()

    return figure
