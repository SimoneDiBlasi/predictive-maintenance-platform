import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.figure import Figure

from ml_service.analysis.visualizations import (
    plot_correlation_heatmap,
    plot_failure_over_time,
    plot_feature_distributions,
    plot_target_distributions,
)


@pytest.fixture
def valid_dataset() -> pd.DataFrame:
    """Create a valid synthetic predictive maintenance dataset."""
    return pd.DataFrame(
        {
            "Timestamp": pd.date_range(
                "2024-01-01",
                periods=4,
                freq="min",
            ),
            "Temperature_C": [70.0, 75.0, 80.0, 85.0],
            "Vibration_mm_s": [2.0, 2.5, 3.0, 3.5],
            "RotationalSpeed_RPM": [1400, 1500, 1600, 1700],
            "Load_Percent": [50.0, 60.0, 70.0, 80.0],
            "Pressure_bar": [5.0, 5.1, 5.2, 5.3],
            "Current_A": [12.0, 13.0, 14.0, 15.0],
            "OperatingHours": [4000.0, 4000.02, 4000.03, 4000.05],
            "MachineFailureNext24h": [0, 0, 1, 1],
        }
    )


@pytest.fixture(autouse=True)
def close_figures():
    """Close all Matplotlib figures after each test."""
    yield
    plt.close("all")


def test_plot_feature_distributions_returns_figure(
    valid_dataset: pd.DataFrame,
) -> None:
    """Feature distribution plotting should return a figure."""
    result = plot_feature_distributions(valid_dataset)

    assert isinstance(result, Figure)
    assert len(result.axes) == 9
    assert sum(not axis.get_visible() for axis in result.axes) == 2


def test_plot_target_distributions_returns_figure(
    valid_dataset: pd.DataFrame,
) -> None:
    """Target distribution plotting should return a figure."""
    result = plot_target_distributions(valid_dataset)

    assert isinstance(result, Figure)
    assert len(result.axes) == 1


def test_plot_failure_over_time_returns_figure(
    valid_dataset: pd.DataFrame,
) -> None:
    """Failure timeline plotting should return a figure."""
    result = plot_failure_over_time(valid_dataset)

    assert isinstance(result, Figure)
    assert len(result.axes) == 1


@pytest.mark.parametrize("include_targets", [False, True])
def test_plot_correlation_heatmap_returns_figure(
    valid_dataset: pd.DataFrame,
    include_targets: bool,
) -> None:
    """Correlation heatmap plotting should return a figure."""
    result = plot_correlation_heatmap(
        valid_dataset,
        include_targets=include_targets,
    )

    assert isinstance(result, Figure)
    assert len(result.axes) == 2


def test_visualizations_do_not_modify_input(
    valid_dataset: pd.DataFrame,
) -> None:
    """Visualization functions should not modify the dataset."""
    original_dataset = valid_dataset.copy(deep=True)

    plot_feature_distributions(valid_dataset)
    plot_target_distributions(valid_dataset)
    plot_failure_over_time(valid_dataset)
    plot_correlation_heatmap(valid_dataset)
    plot_correlation_heatmap(valid_dataset, include_targets=True)

    pd.testing.assert_frame_equal(
        valid_dataset,
        original_dataset,
    )
