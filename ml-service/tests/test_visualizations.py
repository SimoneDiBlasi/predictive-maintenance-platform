
import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.figure import Figure

from ml_service.analysis.visualizations import (
    plot_correlation_heatmap,
    plot_feature_distributions,
    plot_target_distributions,
)


@pytest.fixture
def valid_dataset() -> pd.DataFrame:
    """
    Create a valid AI4I 2020 dataset for testing.
    """
    return pd.DataFrame(
        {
            "UDI": [1, 2, 3, 4],
            "Product ID": ["L47181", "M14860", "H29424", "L47182"],
            "Type": ["L", "M", "H", "L"],
            "Air temperature [K]": [298.1, 298.2, 298.3, 298.4],
            "Process temperature [K]": [308.6, 308.7, 308.8, 308.9],
            "Rotational speed [rpm]": [1551, 1408, 1498, 1600],
            "Torque [Nm]": [42.8, 46.3, 45.0, 40.0],
            "Tool wear [min]": [0, 3, 5, 10],
            "Machine failure": [0, 1, 0, 1],
            "TWF": [0, 1, 0, 1],
            "HDF": [0, 0, 0, 0],
            "PWF": [0, 0, 0, 0],
            "OSF": [0, 0, 0, 0],
            "RNF": [0, 0, 0, 0],
        }
    )


@pytest.fixture(autouse=True)
def close_figures():
    """
    Close all Matplotlib figures after each test.
    """
    yield
    plt.close("all")


def test_plot_feature_distributions_returns_figure(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    Feature distribution plotting should return a Matplotlib figure.
    """
    result = plot_feature_distributions(valid_dataset)

    assert isinstance(result, Figure)
    assert len(result.axes) == 6


def test_plot_target_distributions_returns_figure(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    Target distribution plotting should return a Matplotlib figure.
    """
    result = plot_target_distributions(valid_dataset)

    assert isinstance(result, Figure)
    assert len(result.axes) == 6


@pytest.mark.parametrize("include_targets", [False, True])
def test_plot_correlation_heatmap_returns_figure(
    valid_dataset: pd.DataFrame,
    include_targets: bool,
) -> None:
    """
    Correlation heatmap plotting should return a Matplotlib figure.
    """
    result = plot_correlation_heatmap(
        valid_dataset,
        include_targets=include_targets,
    )

    assert isinstance(result, Figure)
    assert len(result.axes) == 2


def test_visualizations_do_not_modify_input(
    valid_dataset: pd.DataFrame,
) -> None:
    """
    Visualization functions should not modify the original dataset.
    """
    original_dataset = valid_dataset.copy(deep=True)

    plot_feature_distributions(valid_dataset)
    plot_target_distributions(valid_dataset)
    plot_correlation_heatmap(valid_dataset)
    plot_correlation_heatmap(valid_dataset, include_targets=True)

    pd.testing.assert_frame_equal(
        valid_dataset,
        original_dataset,
    )
