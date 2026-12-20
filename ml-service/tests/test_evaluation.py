import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from ml_service.evaluation import (
    EvaluationWorkflow,
    calculate_binary_metrics,
    compare_validation_results,
    evaluate_test_predictions,
    evaluate_thresholds,
    evaluate_validation_predictions,
    select_candidate_model,
    select_f1_threshold,
)
from ml_service.evaluation.reporting import export_evaluation_report
from ml_service.evaluation.visualizations import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_learning_curve,
    plot_model_comparison,
    plot_precision_recall_curves,
    plot_roc_curves,
    plot_threshold_metrics,
    plot_training_history,
)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def balanced_labels() -> np.ndarray:
    return np.array([0, 0, 1, 1])


def test_calculate_binary_metrics_returns_full_metric_set(
    balanced_labels: np.ndarray,
) -> None:
    metrics = calculate_binary_metrics(
        balanced_labels,
        np.array([0, 1, 1, 0]),
        np.array([0.1, 0.7, 0.8, 0.2]),
    )

    assert metrics.accuracy == pytest.approx(0.5)
    assert metrics.precision == pytest.approx(0.5)
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.f1_score == pytest.approx(0.5)
    assert metrics.roc_auc == pytest.approx(0.75)
    assert metrics.pr_auc == pytest.approx(5 / 6)
    assert metrics.specificity == pytest.approx(0.5)
    assert metrics.balanced_accuracy == pytest.approx(0.5)
    assert metrics.confusion_matrix == ((1, 1), (1, 1))
    assert metrics.false_negative == 1


@pytest.mark.parametrize(
    ("y_true", "y_predicted", "probabilities", "message"),
    [
        ([0, 1], [0], [0.1, 0.9], "equal lengths"),
        ([0, 0], [0, 0], [0.1, 0.2], "both classes"),
        ([0, 1], [0, 1], [0.1, np.nan], "finite values"),
        ([0, 1], [0, 2], [0.1, 0.9], "binary values"),
    ],
)
def test_calculate_metrics_rejects_invalid_inputs(
    y_true: list[int],
    y_predicted: list[int],
    probabilities: list[float],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        calculate_binary_metrics(y_true, y_predicted, probabilities)


def test_threshold_sweep_and_selection_use_f1(
    balanced_labels: np.ndarray,
) -> None:
    probabilities = np.array([0.1, 0.2, 0.7, 0.9])
    table = evaluate_thresholds(
        balanced_labels,
        probabilities,
        thresholds=[0.2, 0.5, 0.8],
    )
    selection = select_f1_threshold(
        balanced_labels,
        probabilities,
        thresholds=[0.2, 0.5, 0.8],
    )

    assert table.columns.tolist() == [
        "threshold",
        "precision",
        "recall",
        "f1_score",
    ]
    assert selection.threshold == pytest.approx(0.5)
    assert selection.table["f1_score"].max() == pytest.approx(1.0)


def test_validation_evaluation_selects_threshold_and_test_uses_it() -> None:
    validation_labels = np.array([0, 0, 0, 1, 1, 1])
    validation_probabilities = np.array([0.1, 0.2, 0.3, 0.4, 0.7, 0.9])
    validation = evaluate_validation_predictions(
        "forest",
        validation_labels,
        validation_probabilities,
        thresholds=[0.2, 0.4, 0.8],
    )
    test = evaluate_test_predictions(
        "forest",
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.5, 0.7, 0.9]),
        threshold=validation.threshold,
    )

    assert validation.threshold == pytest.approx(0.4)
    assert test.threshold == validation.threshold
    assert test.metrics.confusion_matrix == ((1, 1), (0, 2))


def test_workflow_selects_on_validation_and_evaluates_test_once() -> None:
    labels = np.array([0, 0, 0, 1, 1, 1])
    workflow = EvaluationWorkflow()
    workflow.evaluate_validation(
        "logistic",
        labels,
        np.array([0.1, 0.2, 0.7, 0.3, 0.8, 0.9]),
        thresholds=[0.4, 0.5, 0.6],
    )
    workflow.evaluate_validation(
        "forest",
        labels,
        np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9]),
        thresholds=[0.4, 0.5, 0.6],
    )

    assert workflow.select_candidate() == "forest"
    with pytest.raises(ValueError, match="Only the selected candidate"):
        workflow.evaluate_candidate_on_test(
            "logistic",
            labels,
            np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9]),
        )

    workflow.evaluate_candidate_on_test(
        "forest",
        labels,
        np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9]),
    )
    with pytest.raises(RuntimeError, match="already been evaluated"):
        workflow.evaluate_candidate_on_test(
            "forest",
            labels,
            np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9]),
        )


def test_comparison_ranks_models_by_validation_pr_auc() -> None:
    labels = np.array([0, 0, 0, 1, 1, 1])
    results = {
        "weak": evaluate_validation_predictions(
            "weak",
            labels,
            np.array([0.1, 0.8, 0.2, 0.3, 0.4, 0.9]),
            thresholds=[0.5],
        ),
        "strong": evaluate_validation_predictions(
            "strong",
            labels,
            np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9]),
            thresholds=[0.5],
        ),
    }

    comparison = compare_validation_results(results)

    assert comparison["model_name"].tolist() == ["strong", "weak"]
    assert select_candidate_model(results) == "strong"


def test_evaluation_visualizations_return_figures(
    balanced_labels: np.ndarray,
) -> None:
    metrics = calculate_binary_metrics(
        balanced_labels,
        np.array([0, 1, 1, 0]),
        np.array([0.1, 0.7, 0.8, 0.2]),
    )
    thresholds = evaluate_thresholds(
        balanced_labels,
        np.array([0.1, 0.7, 0.8, 0.2]),
        [0.2, 0.5, 0.8],
    )
    comparison = pd.DataFrame(
        {
            "model_name": ["baseline"],
            "f1_score": [metrics.f1_score],
            "pr_auc": [metrics.pr_auc],
        }
    )
    figures = [
        plot_confusion_matrix(metrics),
        plot_roc_curves(
            balanced_labels,
            {"baseline": np.array([0.1, 0.7, 0.8, 0.2])},
        ),
        plot_precision_recall_curves(
            balanced_labels,
            {"baseline": np.array([0.1, 0.7, 0.8, 0.2])},
        ),
        plot_threshold_metrics({"baseline": thresholds}, {"baseline": 0.5}),
        plot_model_comparison(comparison),
        plot_feature_importance(["a", "b"], [0.2, 0.8]),
        plot_learning_curve([0.8, 0.5], [0.9, 0.6]),
        plot_training_history({"loss": [0.8, 0.5], "val_loss": [0.9, 0.6]}),
    ]

    assert all(isinstance(figure, Figure) for figure in figures)


def test_report_exports_metrics_thresholds_metadata_and_png(
    tmp_path: Path,
    balanced_labels: np.ndarray,
) -> None:
    validation = evaluate_validation_predictions(
        "baseline",
        balanced_labels,
        np.array([0.1, 0.7, 0.8, 0.2]),
        thresholds=[0.3, 0.5],
    )
    test = evaluate_test_predictions(
        "baseline",
        balanced_labels,
        np.array([0.1, 0.7, 0.8, 0.2]),
        validation.threshold,
    )
    figure = plot_confusion_matrix(test.metrics)
    report_path = export_evaluation_report(
        output_dir=tmp_path / "evaluation",
        validation_results={"baseline": validation},
        candidate_model="baseline",
        final_test_result=test,
        metadata={"random_state": 42},
        figures={"confusion_matrix": figure},
    )

    output_dir = report_path.parent
    metrics = pd.read_csv(output_dir / "metrics.csv")
    metadata = json.loads(
        (output_dir / "evaluation_metadata.json").read_text(encoding="utf-8")
    )
    validation_results = json.loads(
        (output_dir / "validation_results.json").read_text(encoding="utf-8")
    )
    final_test_results = json.loads(
        (output_dir / "final_test_results.json").read_text(encoding="utf-8")
    )
    with ZipFile(output_dir / "evaluation_results.xlsx") as workbook:
        workbook_xml = ElementTree.fromstring(workbook.read("xl/workbook.xml"))
    namespaces = {
        "spreadsheet": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    }
    workbook_sheets = {
        sheet.attrib["name"]
        for sheet in workbook_xml.findall(".//spreadsheet:sheet", namespaces)
    }

    assert report_path.is_file()
    assert (output_dir / "thresholds_baseline.csv").is_file()
    assert (output_dir / "model_comparison.csv").is_file()
    assert (output_dir / "confusion_matrix.png").is_file()
    assert (output_dir / "evaluation_results.xlsx").is_file()
    assert {
        "Metrics",
        "Comparison",
        "Threshold_baseline",
        "Run Metadata",
    }.issubset(workbook_sheets)
    assert metrics["phase"].tolist() == ["validation", "test"]
    assert metadata["thresholds"]["baseline"] == pytest.approx(validation.threshold)
    assert metadata["random_state"] == 42
    assert "synthetic" in metadata["dataset_limitations"]
    assert validation_results["models"]["baseline"]["threshold"] == pytest.approx(
        validation.threshold
    )
    assert final_test_results["model_name"] == "baseline"
    assert final_test_results["threshold"] == pytest.approx(validation.threshold)
    assert "evaluated once" in report_path.read_text(encoding="utf-8")
