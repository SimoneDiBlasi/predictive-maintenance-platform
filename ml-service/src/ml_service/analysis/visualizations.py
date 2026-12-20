from math import ceil

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from ml_service.analysis.correlations import (
    calculate_feature_correlations,
    calculate_feature_target_correlations,
)
from ml_service.datasets.constants import (
    NUMERIC_FEATURE_COLUMNS,
    TARGET_COLUMNS,
    TIMESTAMP_COLUMN,
)


def plot_feature_distributions(
    dataset: pd.DataFrame,
    sample_size: int = 100_000,
    random_state: int = 42,
) -> Figure:
    """
    Plot distributions of numerical input features.

    A sample is used for visualization to reduce memory usage
    and rendering time on large datasets.

    Args:
        dataset: Validated predictive maintenance dataset.
        sample_size: Maximum number of records used for plotting.
        random_state: Random seed for reproducible sampling.

    Returns:
        Figure containing feature distribution plots.
    """
    sample = dataset.sample(
        n=min(sample_size, len(dataset)),
        random_state=random_state,
    )

    columns = 3
    rows = ceil(len(NUMERIC_FEATURE_COLUMNS) / columns)
    figure, axes = plt.subplots(
        nrows=rows,
        ncols=columns,
        figsize=(14, 12),
    )

    axes = axes.flatten()

    for index, feature in enumerate(NUMERIC_FEATURE_COLUMNS):
        axis = axes[index]

        sns.histplot(
            data=sample,
            x=feature,
            ax=axis,
        )

        axis.set_title(f"Distribution of {feature}")
        axis.set_xlabel(feature)
        axis.set_ylabel("Frequency")

    for axis in axes[len(NUMERIC_FEATURE_COLUMNS) :]:
        axis.set_visible(False)

    figure.tight_layout()

    return figure


def plot_target_distributions(
    dataset: pd.DataFrame,
) -> Figure:
    """
    Plot positive and negative class distributions for targets.

    Args:
        dataset: Validated predictive maintenance dataset.

    Returns:
        Figure containing target distribution plots.
    """
    figure, axes = plt.subplots(
        nrows=1,
        ncols=len(TARGET_COLUMNS),
        figsize=(7 * len(TARGET_COLUMNS), 5),
        squeeze=False,
    )

    axes = axes.flatten()

    for index, target in enumerate(TARGET_COLUMNS):
        axis = axes[index]

        distribution = dataset[target].value_counts().reindex([0, 1], fill_value=0)

        axis.bar(
            ["No failure", "Failure"],
            distribution.values,
        )

        axis.set_title(f"Distribution of {target}")
        axis.set_ylabel("Number of records")

        for bar in axis.patches:
            axis.annotate(
                f"{int(bar.get_height()):,}",
                (
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                ),
                ha="center",
                va="bottom",
            )

    figure.tight_layout()

    return figure


def plot_failure_over_time(
    dataset: pd.DataFrame,
) -> Figure:
    """
    Plot the number of failures over time using daily aggregation.

    Args:
        dataset: Validated predictive maintenance dataset.

    Returns:
        Figure containing daily failure counts.
    """
    daily_failures = (
        dataset.assign(Date=pd.to_datetime(dataset[TIMESTAMP_COLUMN]).dt.floor("D"))
        .groupby("Date")[TARGET_COLUMNS[0]]
        .sum()
    )

    figure, axis = plt.subplots(
        figsize=(14, 6),
    )

    axis.plot(
        daily_failures.index,
        daily_failures.values,
    )

    axis.set_title("Daily Machine Failures Over Time")
    axis.set_xlabel("Date")
    axis.set_ylabel("Failure Count")

    figure.tight_layout()

    return figure


def plot_correlation_heatmap(
    dataset: pd.DataFrame,
    include_targets: bool = False,
) -> Figure:
    """
    Plot a heatmap of feature correlations or feature-target correlations.

    Args:
        dataset: Validated predictive maintenance dataset.
        include_targets: Whether to include target correlations.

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
