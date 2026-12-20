from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np
import pandas as pd

from ml_service.evaluation.metrics import (
    BinaryClassificationMetrics,
    calculate_binary_metrics,
    validate_binary_labels,
    validate_failure_probabilities,
)
from ml_service.evaluation.thresholds import (
    ThresholdSelection,
    select_f1_threshold,
)


@dataclass(frozen=True)
class ModelValidationResult:
    model_name: str
    threshold: float
    metrics: BinaryClassificationMetrics
    threshold_table: pd.DataFrame


@dataclass(frozen=True)
class FinalTestResult:
    model_name: str
    threshold: float
    metrics: BinaryClassificationMetrics


def evaluate_validation_predictions(
    model_name: str,
    y_true: np.ndarray,
    failure_probabilities: np.ndarray,
    thresholds: tuple[float, ...] | list[float] | np.ndarray | None = None,
) -> ModelValidationResult:
    """Select a threshold by validation F1 and report validation metrics."""
    if not model_name.strip():
        raise ValueError("model_name must not be empty.")

    selection: ThresholdSelection
    if thresholds is None:
        selection = select_f1_threshold(y_true, failure_probabilities)
    else:
        selection = select_f1_threshold(
            y_true,
            failure_probabilities,
            thresholds,
        )

    actual = validate_binary_labels(
        y_true,
        name="y_true",
        require_both_classes=True,
    )
    probabilities = validate_failure_probabilities(
        failure_probabilities,
        expected_length=actual.size,
    )
    predicted = (probabilities >= selection.threshold).astype(int)

    return ModelValidationResult(
        model_name=model_name,
        threshold=selection.threshold,
        metrics=calculate_binary_metrics(actual, predicted, probabilities),
        threshold_table=selection.table,
    )


def evaluate_test_predictions(
    model_name: str,
    y_true: np.ndarray,
    failure_probabilities: np.ndarray,
    threshold: float,
) -> FinalTestResult:
    """Evaluate test probabilities using a previously selected threshold."""
    if not model_name.strip():
        raise ValueError("model_name must not be empty.")

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not isfinite(threshold)
        or not 0.0 <= threshold <= 1.0
    ):
        raise ValueError("threshold must be a finite number between 0 and 1.")

    actual = validate_binary_labels(
        y_true,
        name="y_true",
        require_both_classes=True,
    )
    probabilities = validate_failure_probabilities(
        failure_probabilities,
        expected_length=actual.size,
    )
    predicted = (probabilities >= threshold).astype(int)

    return FinalTestResult(
        model_name=model_name,
        threshold=float(threshold),
        metrics=calculate_binary_metrics(actual, predicted, probabilities),
    )


class EvaluationWorkflow:
    """Validation-first workflow that permits one final test evaluation."""

    def __init__(self) -> None:
        self._validation_results: dict[str, ModelValidationResult] = {}
        self._candidate_model: str | None = None
        self._final_test_result: FinalTestResult | None = None

    @property
    def validation_results(self) -> dict[str, ModelValidationResult]:
        return self._validation_results.copy()

    @property
    def candidate_model(self) -> str | None:
        return self._candidate_model

    @property
    def final_test_result(self) -> FinalTestResult | None:
        return self._final_test_result

    def evaluate_validation(
        self,
        model_name: str,
        y_true: np.ndarray,
        failure_probabilities: np.ndarray,
        thresholds: tuple[float, ...] | list[float] | np.ndarray | None = None,
    ) -> ModelValidationResult:
        if self._candidate_model is not None:
            raise RuntimeError("Validation is closed after candidate selection.")

        if model_name in self._validation_results:
            raise ValueError(f"Validation for model '{model_name}' already exists.")

        result = evaluate_validation_predictions(
            model_name,
            y_true,
            failure_probabilities,
            thresholds,
        )
        self._validation_results[model_name] = result
        return result

    def select_candidate(self) -> str:
        if self._candidate_model is not None:
            raise RuntimeError("A candidate model has already been selected.")

        if not self._validation_results:
            raise RuntimeError("At least one validation result is required.")

        from ml_service.evaluation.comparison import select_candidate_model

        self._candidate_model = select_candidate_model(self._validation_results)
        return self._candidate_model

    def evaluate_candidate_on_test(
        self,
        model_name: str,
        y_true: np.ndarray,
        failure_probabilities: np.ndarray,
    ) -> FinalTestResult:
        if self._candidate_model is None:
            raise RuntimeError("Select the candidate using validation first.")

        if model_name != self._candidate_model:
            raise ValueError("Only the selected candidate can be evaluated on test.")

        if self._final_test_result is not None:
            raise RuntimeError("The final test set has already been evaluated.")

        candidate = self._validation_results[self._candidate_model]
        self._final_test_result = evaluate_test_predictions(
            model_name,
            y_true,
            failure_probabilities,
            candidate.threshold,
        )
        return self._final_test_result
