from collections.abc import Mapping

import pandas as pd

from ml_service.evaluation.evaluator import ModelValidationResult

COMPARISON_COLUMNS = [
    "model_name",
    "threshold",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "pr_auc",
    "specificity",
    "balanced_accuracy",
]


def compare_validation_results(
    results: Mapping[str, ModelValidationResult],
) -> pd.DataFrame:
    """Create a validation-only comparison ranked by PR-AUC then F1."""
    if not results:
        raise ValueError("At least one validation result is required.")

    records = []
    for model_name, result in results.items():
        if model_name != result.model_name:
            raise ValueError("Validation result keys must match model names.")

        records.append(
            {
                "model_name": model_name,
                "threshold": result.threshold,
                "accuracy": result.metrics.accuracy,
                "precision": result.metrics.precision,
                "recall": result.metrics.recall,
                "f1_score": result.metrics.f1_score,
                "roc_auc": result.metrics.roc_auc,
                "pr_auc": result.metrics.pr_auc,
                "specificity": result.metrics.specificity,
                "balanced_accuracy": result.metrics.balanced_accuracy,
            }
        )

    return (
        pd.DataFrame.from_records(records, columns=COMPARISON_COLUMNS)
        .sort_values(
            ["pr_auc", "f1_score", "model_name"],
            ascending=[False, False, True],
            kind="stable",
        )
        .reset_index(drop=True)
    )


def select_candidate_model(
    results: Mapping[str, ModelValidationResult],
) -> str:
    """Select the candidate by validation PR-AUC, with F1 as tie-breaker."""
    comparison = compare_validation_results(results)
    return str(comparison.iloc[0]["model_name"])
