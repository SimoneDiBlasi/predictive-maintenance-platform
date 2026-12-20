from pathlib import Path

import matplotlib.pyplot as plt

from ml_service.analysis.correlations import (
    calculate_feature_correlations,
    calculate_feature_target_correlations,
)
from ml_service.analysis.descriptive import (
    describe_features,
    describe_targets,
    describe_timestamps,
)
from ml_service.analysis.visualizations import (
    plot_correlation_heatmap,
    plot_failure_over_time,
    plot_feature_distributions,
    plot_target_distributions,
)
from ml_service.config import get_settings
from ml_service.datasets.loader import load_dataset
from ml_service.datasets.summary import summarize_dataset
from ml_service.datasets.validation import validate_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "eda"


def run_eda(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> None:
    """
    Execute exploratory data analysis on the machine telemetry dataset.

    Args:
        output_dir: Directory where EDA reports and visualizations are saved.
    """
    dataset = load_dataset(get_settings().dataset_path)

    validate_dataset(dataset)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate dataset summary.
    summary = summarize_dataset(dataset)

    # Generate descriptive statistics.
    feature_statistics = describe_features(dataset)
    target_statistics = describe_targets(dataset)
    timestamp_statistics = describe_timestamps(dataset)

    # Calculate correlations.
    feature_correlations = calculate_feature_correlations(dataset)

    feature_target_correlations = calculate_feature_target_correlations(dataset)

    # Save tabular reports.
    feature_statistics.to_csv(output_dir / "feature_statistics.csv")

    target_statistics.to_csv(output_dir / "target_statistics.csv")

    feature_correlations.to_csv(output_dir / "feature_correlations.csv")

    feature_target_correlations.to_csv(output_dir / "feature_target_correlations.csv")

    # Generate visualizations.
    figures = {
        "feature_distributions": plot_feature_distributions(dataset),
        "target_distributions": plot_target_distributions(dataset),
        "feature_correlations": plot_correlation_heatmap(dataset),
        "feature_target_correlations": plot_correlation_heatmap(
            dataset,
            include_targets=True,
        ),
        "failure_over_time": plot_failure_over_time(dataset),
    }

    # Save and close visualizations.
    for name, figure in figures.items():
        figure.savefig(
            output_dir / f"{name}.png",
            dpi=150,
            bbox_inches="tight",
        )

        plt.close(figure)

    # Save dataset summary.
    summary_lines = [
        f"Dataset: {summary['dataset_name']}",
        f"Records: {summary['records']:,}",
        f"Columns: {summary['columns']}",
        "",
        "Timestamp range:",
        str(timestamp_statistics),
        "",
        "Target distribution:",
        str(summary["target_distribution"]),
        "",
        "Missing values:",
        str(summary["missing_values"]),
    ]

    (output_dir / "dataset_summary.txt").write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )


if __name__ == "__main__":
    run_eda()
