from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import precision_recall_curve, roc_curve

from ml_service.evaluation.metrics import BinaryClassificationMetrics


def plot_confusion_matrix(
    metrics: BinaryClassificationMetrics,
    title: str = "Confusion Matrix",
) -> Figure:
    matrix = np.asarray(metrics.confusion_matrix)
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Predicted healthy", "Predicted failure"],
        yticklabels=["Actual healthy", "Actual failure"],
        title=title,
        xlabel="Predicted label",
        ylabel="Actual label",
    )

    midpoint = matrix.max() / 2
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                f"{matrix[row, column]:,}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > midpoint else "black",
            )

    figure.tight_layout()
    return figure


def plot_roc_curves(
    y_true: np.ndarray,
    probabilities_by_model: Mapping[str, np.ndarray],
) -> Figure:
    figure, axis = plt.subplots(figsize=(7, 6))

    for model_name, probabilities in probabilities_by_model.items():
        false_positive_rate, true_positive_rate, _ = roc_curve(
            y_true,
            probabilities,
        )
        axis.plot(false_positive_rate, true_positive_rate, label=model_name)

    axis.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    axis.set(
        title="ROC Curves (validation)",
        xlabel="False positive rate",
        ylabel="True positive rate",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend()
    figure.tight_layout()
    return figure


def plot_precision_recall_curves(
    y_true: np.ndarray,
    probabilities_by_model: Mapping[str, np.ndarray],
) -> Figure:
    figure, axis = plt.subplots(figsize=(7, 6))

    for model_name, probabilities in probabilities_by_model.items():
        precision, recall, _ = precision_recall_curve(y_true, probabilities)
        axis.plot(recall, precision, label=model_name)

    axis.set(
        title="Precision-Recall Curves (validation)",
        xlabel="Recall",
        ylabel="Precision",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend()
    figure.tight_layout()
    return figure


def plot_threshold_metrics(
    threshold_tables: Mapping[str, pd.DataFrame],
    selected_thresholds: Mapping[str, float],
) -> Figure:
    if not threshold_tables:
        raise ValueError("At least one threshold table is required.")

    figure, axis = plt.subplots(figsize=(9, 6))
    for model_name, table in threshold_tables.items():
        required = {"threshold", "precision", "recall", "f1_score"}
        if not required.issubset(table.columns):
            raise ValueError(
                f"Threshold table for '{model_name}' is missing required columns."
            )

        for metric in ("precision", "recall", "f1_score"):
            axis.plot(table["threshold"], table[metric], label=f"{model_name} {metric}")

        if model_name in selected_thresholds:
            axis.axvline(
                selected_thresholds[model_name],
                linestyle=":",
                alpha=0.5,
            )

    axis.set(
        title="Validation Precision, Recall and F1 by Threshold",
        xlabel="Decision threshold",
        ylabel="Score",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend()
    figure.tight_layout()
    return figure


def plot_model_comparison(comparison: pd.DataFrame) -> Figure:
    required = {"model_name", "f1_score", "pr_auc"}
    if comparison.empty or not required.issubset(comparison.columns):
        raise ValueError("Comparison must contain model_name, f1_score and pr_auc.")

    figure, axis = plt.subplots(figsize=(8, 6))
    positions = np.arange(len(comparison))
    width = 0.38
    axis.bar(
        positions - width / 2,
        comparison["f1_score"],
        width,
        label="F1 at selected validation threshold",
    )
    axis.bar(
        positions + width / 2,
        comparison["pr_auc"],
        width,
        label="PR-AUC (average precision)",
    )
    axis.set(
        title="Model Comparison (validation)",
        ylabel="Score",
        xticks=positions,
        xticklabels=comparison["model_name"],
        ylim=(0, 1),
    )
    axis.legend()
    figure.tight_layout()
    return figure


def plot_feature_importance(
    feature_names: Sequence[str],
    importances: Sequence[float],
    title: str = "Random Forest Feature Importance",
) -> Figure:
    names = np.asarray(feature_names, dtype=str)
    values = np.asarray(importances, dtype=float)
    if (
        names.ndim != 1
        or values.ndim != 1
        or names.size == 0
        or names.size != values.size
        or not np.isfinite(values).all()
    ):
        raise ValueError(
            "Feature names and finite importances must have equal lengths."
        )

    order = np.argsort(values)
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.barh(names[order], values[order])
    axis.set(title=title, xlabel="Importance")
    figure.tight_layout()
    return figure


def plot_learning_curve(
    training_loss: Sequence[float],
    validation_loss: Sequence[float],
) -> Figure:
    """Plot the MLP's train and validation loss across training epochs."""
    train_values = np.asarray(training_loss, dtype=float)
    validation_values = np.asarray(validation_loss, dtype=float)
    if (
        train_values.ndim != 1
        or validation_values.ndim != 1
        or train_values.size == 0
        or train_values.size != validation_values.size
        or not np.isfinite(train_values).all()
        or not np.isfinite(validation_values).all()
    ):
        raise ValueError("Training and validation losses must be finite and aligned.")

    epochs = np.arange(1, train_values.size + 1)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(epochs, train_values, label="Training loss")
    axis.plot(epochs, validation_values, label="Validation loss")
    axis.set(title="MLP Learning Curve", xlabel="Epoch", ylabel="Loss")
    axis.legend()
    figure.tight_layout()
    return figure


def plot_training_history(history: Mapping[str, Sequence[float]]) -> Figure:
    if not history:
        raise ValueError("Training history must not be empty.")

    figure, axis = plt.subplots(figsize=(9, 6))
    plotted = False
    for metric_name, values in history.items():
        metric_values = np.asarray(values, dtype=float)
        if metric_values.ndim != 1 or not np.isfinite(metric_values).all():
            raise ValueError(f"Training history '{metric_name}' must be finite.")

        axis.plot(
            np.arange(1, metric_values.size + 1),
            metric_values,
            label=metric_name,
        )
        plotted = True

    if not plotted:
        raise ValueError("Training history must contain at least one metric.")

    axis.set(title="MLP Training History", xlabel="Epoch", ylabel="Metric")
    axis.legend()
    figure.tight_layout()
    return figure
