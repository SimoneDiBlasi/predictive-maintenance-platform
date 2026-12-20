import json
import re
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from ml_service.evaluation.comparison import compare_validation_results
from ml_service.evaluation.evaluator import (
    FinalTestResult,
    ModelValidationResult,
)
from ml_service.evaluation.metrics import BinaryClassificationMetrics

DEFAULT_DATASET_LIMITATIONS = (
    "The telemetry data is synthetic and cannot establish generalization to "
    "real machine operations. The 24-hour label horizon is inferred from the "
    "target name; validate it against the label-generation process before "
    "production use."
)


def _metric_record(
    phase: str,
    model_name: str,
    threshold: float,
    metrics: BinaryClassificationMetrics,
) -> dict[str, object]:
    return {
        "phase": phase,
        "model_name": model_name,
        "threshold": threshold,
        "accuracy": metrics.accuracy,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1_score": metrics.f1_score,
        "roc_auc": metrics.roc_auc,
        "pr_auc": metrics.pr_auc,
        "specificity": metrics.specificity,
        "balanced_accuracy": metrics.balanced_accuracy,
        "true_negative": metrics.true_negative,
        "false_positive": metrics.false_positive,
        "false_negative": metrics.false_negative,
        "true_positive": metrics.true_positive,
    }


def _safe_filename(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return normalized or "model"


def _safe_sheet_name(value: str) -> str:
    return re.sub(r"[\[\]:*?/\\]+", "_", value)[:31] or "Results"


def _markdown_table(table: pd.DataFrame) -> str:
    headers = [str(column) for column in table.columns]
    rows = [
        [str(value) for value in row]
        for row in table.itertuples(index=False, name=None)
    ]
    separator = ["---"] * len(headers)
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(separator) + " |",
            *("| " + " | ".join(row) + " |" for row in rows),
        ]
    )


def export_evaluation_report(
    output_dir: Path,
    validation_results: Mapping[str, ModelValidationResult],
    candidate_model: str,
    final_test_result: FinalTestResult,
    metadata: Mapping[str, object] | None = None,
    figures: Mapping[str, Figure] | None = None,
    dataset_limitations: str = DEFAULT_DATASET_LIMITATIONS,
) -> Path:
    """Export metrics, thresholds, metadata, figures and a Markdown summary."""
    if candidate_model not in validation_results:
        raise ValueError("candidate_model must have a validation result.")

    if final_test_result.model_name != candidate_model:
        raise ValueError("The final test result must belong to the candidate model.")

    output_dir.mkdir(parents=True, exist_ok=True)
    comparison = compare_validation_results(validation_results)
    metric_records = [
        _metric_record(
            "validation",
            result.model_name,
            result.threshold,
            result.metrics,
        )
        for result in validation_results.values()
    ]
    metric_records.append(
        _metric_record(
            "test",
            final_test_result.model_name,
            final_test_result.threshold,
            final_test_result.metrics,
        )
    )
    pd.DataFrame.from_records(metric_records).to_csv(
        output_dir / "metrics.csv",
        index=False,
    )
    metrics_table = pd.DataFrame.from_records(metric_records)
    comparison.to_csv(output_dir / "model_comparison.csv", index=False)

    for model_name, result in validation_results.items():
        result.threshold_table.to_csv(
            output_dir / f"thresholds_{_safe_filename(model_name)}.csv",
            index=False,
        )

    validation_payload = {
        model_name: {
            "threshold": result.threshold,
            "metrics": _metric_record(
                "validation",
                model_name,
                result.threshold,
                result.metrics,
            ),
            "threshold_sweep": result.threshold_table.to_dict(orient="records"),
        }
        for model_name, result in validation_results.items()
    }
    (output_dir / "validation_results.json").write_text(
        json.dumps(
            {
                "threshold_selection": "maximum validation F1",
                "models": validation_payload,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    (output_dir / "final_test_results.json").write_text(
        json.dumps(
            {
                "model_name": final_test_result.model_name,
                "threshold": final_test_result.threshold,
                "metrics": _metric_record(
                    "test",
                    final_test_result.model_name,
                    final_test_result.threshold,
                    final_test_result.metrics,
                ),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    report_metadata: dict[str, object] = dict(metadata or {})
    report_metadata.update(
        {
            "candidate_model": candidate_model,
            "threshold_selection": "maximum validation F1",
            "model_selection": "validation PR-AUC, F1 tie-break",
            "thresholds": {
                name: result.threshold for name, result in validation_results.items()
            },
            "final_test_threshold": final_test_result.threshold,
            "dataset_limitations": dataset_limitations,
        }
    )
    (output_dir / "evaluation_metadata.json").write_text(
        json.dumps(report_metadata, indent=2, default=str),
        encoding="utf-8",
    )

    with pd.ExcelWriter(
        output_dir / "evaluation_results.xlsx",
        engine="xlsxwriter",
    ) as workbook:
        metrics_table.to_excel(workbook, sheet_name="Metrics", index=False)
        comparison.to_excel(workbook, sheet_name="Comparison", index=False)

        for model_name, result in validation_results.items():
            result.threshold_table.to_excel(
                workbook,
                sheet_name=_safe_sheet_name(f"Threshold_{model_name}"),
                index=False,
            )

        metadata_rows = [
            {
                "setting": key,
                "value": json.dumps(value, default=str)
                if isinstance(value, (dict, list, tuple))
                else str(value),
            }
            for key, value in report_metadata.items()
        ]
        pd.DataFrame(metadata_rows).to_excel(
            workbook,
            sheet_name="Run Metadata",
            index=False,
        )

        parameter_rows = [
            {
                "model": model_name,
                "parameter": parameter,
                "value": json.dumps(value, default=str)
                if isinstance(value, (dict, list, tuple))
                else str(value),
            }
            for model_name, parameters in report_metadata.get(
                "model_parameters",
                {},
            ).items()
            for parameter, value in parameters.items()
        ]
        if parameter_rows:
            pd.DataFrame(parameter_rows).to_excel(
                workbook,
                sheet_name="Model Parameters",
                index=False,
            )

    for figure_name, figure in (figures or {}).items():
        figure.savefig(
            output_dir / f"{_safe_filename(figure_name)}.png",
            dpi=150,
            bbox_inches="tight",
        )

    validation_table = _markdown_table(comparison)
    test_record = _metric_record(
        "test",
        final_test_result.model_name,
        final_test_result.threshold,
        final_test_result.metrics,
    )
    test_table = pd.DataFrame([test_record]).drop(columns=["phase", "model_name"])
    test_table = _markdown_table(test_table)
    report = "\n".join(
        [
            "# Model Evaluation Report",
            "",
            f"Selected candidate (validation PR-AUC): **{candidate_model}**",
            "",
            "## Validation comparison",
            "",
            validation_table,
            "",
            (
                "Each threshold was selected on validation by maximum F1. "
                "Candidate ranking uses validation PR-AUC, with F1 as tie-break."
            ),
            "",
            "## Final test evaluation",
            "",
            f"Threshold: **{final_test_result.threshold:.4f}**",
            "",
            test_table,
            "",
            "The test set was evaluated once, only for the selected candidate.",
            "",
            "## Dataset limitations",
            "",
            dataset_limitations,
            "",
            (
                "Run configuration and selected thresholds are in "
                "`evaluation_metadata.json`."
            ),
        ]
    )
    report_path = output_dir / "evaluation_report.md"
    report_path.write_text(report, encoding="utf-8")
    return report_path
