from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from ml_service.evaluation.metrics import (
    validate_binary_labels,
    validate_failure_probabilities,
)

DEFAULT_THRESHOLDS = tuple(value / 100 for value in range(1, 100))


@dataclass(frozen=True)
class ThresholdSelection:
    threshold: float
    table: pd.DataFrame


def evaluate_thresholds(
    y_true: np.ndarray,
    failure_probabilities: np.ndarray,
    thresholds: tuple[float, ...] | list[float] | np.ndarray = DEFAULT_THRESHOLDS,
) -> pd.DataFrame:
    """Calculate precision, recall and F1 for candidate thresholds."""
    actual = validate_binary_labels(
        y_true,
        name="y_true",
        require_both_classes=True,
    )
    probabilities = validate_failure_probabilities(
        failure_probabilities,
        expected_length=actual.size,
    )
    try:
        threshold_values = np.asarray(thresholds, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Thresholds must be numeric.") from error

    if (
        threshold_values.ndim != 1
        or threshold_values.size == 0
        or not np.isfinite(threshold_values).all()
        or ((threshold_values < 0.0) | (threshold_values > 1.0)).any()
    ):
        raise ValueError("Thresholds must be a non-empty sequence in [0, 1].")

    if np.unique(threshold_values).size != threshold_values.size:
        raise ValueError("Threshold values must be unique.")

    records = []
    for threshold in threshold_values:
        predicted = (probabilities >= threshold).astype(int)
        records.append(
            {
                "threshold": float(threshold),
                "precision": float(precision_score(actual, predicted, zero_division=0)),
                "recall": float(recall_score(actual, predicted, zero_division=0)),
                "f1_score": float(f1_score(actual, predicted, zero_division=0)),
            }
        )

    return pd.DataFrame.from_records(records)


def select_f1_threshold(
    y_true: np.ndarray,
    failure_probabilities: np.ndarray,
    thresholds: tuple[float, ...] | list[float] | np.ndarray = DEFAULT_THRESHOLDS,
) -> ThresholdSelection:
    """Select the validation threshold with maximum F1.

    Ties are resolved by higher recall, then higher precision, then the
    higher threshold, keeping selection deterministic.
    """
    table = evaluate_thresholds(y_true, failure_probabilities, thresholds)
    ranked = table.sort_values(
        ["f1_score", "recall", "precision", "threshold"],
        ascending=[False, False, False, False],
        kind="stable",
    )

    return ThresholdSelection(
        threshold=float(ranked.iloc[0]["threshold"]),
        table=table,
    )
