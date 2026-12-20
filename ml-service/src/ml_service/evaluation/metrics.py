from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class BinaryClassificationMetrics:
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    pr_auc: float
    specificity: float
    balanced_accuracy: float
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]

    @property
    def true_negative(self) -> int:
        return self.confusion_matrix[0][0]

    @property
    def false_positive(self) -> int:
        return self.confusion_matrix[0][1]

    @property
    def false_negative(self) -> int:
        return self.confusion_matrix[1][0]

    @property
    def true_positive(self) -> int:
        return self.confusion_matrix[1][1]


def validate_binary_labels(
    labels: np.ndarray,
    *,
    name: str,
    require_both_classes: bool,
) -> np.ndarray:
    """Validate binary labels and return a one-dimensional integer array."""
    array = np.asarray(labels)

    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array.")

    if not np.isin(array, (0, 1)).all():
        raise ValueError(f"{name} must contain only binary values 0 and 1.")

    if require_both_classes and not np.array_equal(
        np.unique(array),
        np.array([0, 1]),
    ):
        raise ValueError(f"{name} must contain both classes 0 and 1.")

    return array.astype(int, copy=False)


def validate_failure_probabilities(
    probabilities: np.ndarray,
    *,
    expected_length: int,
) -> np.ndarray:
    """Validate finite probabilities for the positive class."""
    try:
        array = np.asarray(probabilities, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Failure probabilities must be numeric.") from error

    if array.ndim != 1 or array.size != expected_length:
        raise ValueError(
            "Failure probabilities must be one-dimensional and match the labels."
        )

    if not np.isfinite(array).all() or ((array < 0.0) | (array > 1.0)).any():
        raise ValueError("Failure probabilities must be finite values in [0, 1].")

    return array


def calculate_binary_metrics(
    y_true: np.ndarray,
    y_predicted: np.ndarray,
    failure_probabilities: np.ndarray,
) -> BinaryClassificationMetrics:
    """Calculate thresholded and threshold-independent binary metrics.

    ``pr_auc`` is average precision, which is the project-standard PR-AUC
    measure for the imbalanced failure target.
    """
    actual = validate_binary_labels(
        y_true,
        name="y_true",
        require_both_classes=True,
    )
    predicted = validate_binary_labels(
        y_predicted,
        name="y_predicted",
        require_both_classes=False,
    )

    if predicted.size != actual.size:
        raise ValueError("y_predicted and y_true must have equal lengths.")

    probabilities = validate_failure_probabilities(
        failure_probabilities,
        expected_length=actual.size,
    )
    counts = confusion_matrix(actual, predicted, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (
        int(value) for value in counts.ravel()
    )

    return BinaryClassificationMetrics(
        accuracy=float(accuracy_score(actual, predicted)),
        precision=float(precision_score(actual, predicted, zero_division=0)),
        recall=float(recall_score(actual, predicted, zero_division=0)),
        f1_score=float(f1_score(actual, predicted, zero_division=0)),
        roc_auc=float(roc_auc_score(actual, probabilities)),
        pr_auc=float(average_precision_score(actual, probabilities)),
        specificity=true_negative / (true_negative + false_positive),
        balanced_accuracy=float(balanced_accuracy_score(actual, predicted)),
        confusion_matrix=(
            (true_negative, false_positive),
            (false_negative, true_positive),
        ),
    )
