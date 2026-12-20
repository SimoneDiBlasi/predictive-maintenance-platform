import logging
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from ml_service.config import get_settings
from ml_service.datasets.constants import (
    IDENTIFIER_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    TARGET_COLUMNS,
    TIMESTAMP_COLUMN,
)
from ml_service.datasets.loader import load_dataset
from ml_service.datasets.validation import validate_dataset
from ml_service.evaluation.comparison import compare_validation_results
from ml_service.evaluation.evaluator import EvaluationWorkflow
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
from ml_service.models.logistic_regression import (
    predict_logistic_regression,
)
from ml_service.models.neural_network import (
    predict_mlp_classifier,
    train_mlp_classifier,
)
from ml_service.models.random_forest import (
    create_random_forest_model,
    predict_random_forest,
    select_random_forest_features,
)
from ml_service.preprocessing import prepare_dataset
from ml_service.training import train_logistic_regression

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "evaluation"
VALIDATION_SIZE = 0.2
logger = logging.getLogger(__name__)


def _raw_feature_splits(
    dataset: pd.DataFrame,
    train_index: pd.Index,
    validation_index: pd.Index,
    test_index: pd.Index,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered_dataset = dataset.sort_values(
        [TIMESTAMP_COLUMN, *IDENTIFIER_COLUMNS],
        kind="stable",
    ).reset_index(drop=True)
    all_features = select_random_forest_features(ordered_dataset)
    return (
        all_features.loc[train_index],
        all_features.loc[validation_index],
        all_features.loc[test_index],
    )


def _model_probabilities(
    model_name: str,
    models: dict[str, Any],
    validation_features: dict[str, pd.DataFrame],
) -> np.ndarray:
    model = models[model_name]
    features = validation_features[model_name]

    if model_name == "logistic_regression":
        return predict_logistic_regression(model.model, features).failure_probabilities

    if model_name == "random_forest":
        return predict_random_forest(model, features).failure_probabilities

    return predict_mlp_classifier(model.model, features).failure_probabilities


def run_evaluation(
    dataset_path: Path | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Train, compare on validation, evaluate the winner once on test, report."""
    data_path = dataset_path or get_settings().dataset_path
    logger.info("Loading telemetry dataset from %s", data_path)
    dataset = load_dataset(data_path)
    validate_dataset(dataset)
    logger.info("Loaded and validated %s rows; creating temporal splits", len(dataset))
    prepared = prepare_dataset(dataset, validation_size=VALIDATION_SIZE)

    if prepared.X_validation is None or prepared.y_validation is None:
        raise RuntimeError("The evaluation split must include validation data.")

    forest_train, forest_validation, forest_test = _raw_feature_splits(
        dataset,
        prepared.X_train.index,
        prepared.X_validation.index,
        prepared.X_test.index,
    )
    logger.info(
        "Split ready: train=%s validation=%s test=%s (gap=%s)",
        len(prepared.y_train),
        len(prepared.y_validation),
        len(prepared.y_test),
        prepared.gap,
    )

    logger.info(
        "Training Logistic Regression on %s rows",
        len(prepared.y_train),
    )
    started = perf_counter()
    logistic = train_logistic_regression(
        prepared.X_train,
        prepared.y_train,
        preprocessor=prepared.preprocessor,
        class_weight=prepared.class_weight,
    )
    logger.info(
        "Logistic Regression completed in %.1f seconds", perf_counter() - started
    )

    logger.info("Training Random Forest on %s rows", len(forest_train))
    started = perf_counter()
    random_forest = create_random_forest_model().fit(
        forest_train,
        prepared.y_train,
    )
    logger.info("Random Forest completed in %.1f seconds", perf_counter() - started)

    logger.info("Training TensorFlow MLP on %s rows", len(prepared.y_train))
    started = perf_counter()
    mlp = train_mlp_classifier(prepared)
    logger.info(
        "TensorFlow MLP completed in %.1f seconds (best epoch %s)",
        perf_counter() - started,
        mlp.best_epoch,
    )

    models: dict[str, Any] = {
        "logistic_regression": logistic,
        "random_forest": random_forest,
        "mlp": mlp,
    }
    validation_features = {
        "logistic_regression": prepared.X_validation,
        "random_forest": forest_validation,
        "mlp": prepared.X_validation,
    }
    validation_probabilities = {
        name: _model_probabilities(name, models, validation_features) for name in models
    }

    workflow = EvaluationWorkflow()
    for model_name, probabilities in validation_probabilities.items():
        result = workflow.evaluate_validation(
            model_name,
            prepared.y_validation,
            probabilities,
        )
        logger.info(
            "Validation %s: threshold=%.2f precision=%.3f recall=%.3f "
            "F1=%.3f PR-AUC=%.3f",
            model_name,
            result.threshold,
            result.metrics.precision,
            result.metrics.recall,
            result.metrics.f1_score,
            result.metrics.pr_auc,
        )

    candidate_name = workflow.select_candidate()
    candidate_validation = workflow.validation_results[candidate_name]
    logger.info(
        "Selected %s using validation PR-AUC=%.3f and threshold=%.2f; "
        "evaluating it on test once",
        candidate_name,
        candidate_validation.metrics.pr_auc,
        candidate_validation.threshold,
    )
    test_features = {
        "logistic_regression": prepared.X_test,
        "random_forest": forest_test,
        "mlp": prepared.X_test,
    }
    test_probabilities = _model_probabilities(
        candidate_name,
        models,
        test_features,
    )
    final_test_result = workflow.evaluate_candidate_on_test(
        candidate_name,
        prepared.y_test,
        test_probabilities,
    )
    logger.info(
        "Final test: precision=%.3f recall=%.3f F1=%.3f PR-AUC=%.3f",
        final_test_result.metrics.precision,
        final_test_result.metrics.recall,
        final_test_result.metrics.f1_score,
        final_test_result.metrics.pr_auc,
    )

    comparison = compare_validation_results(workflow.validation_results)
    validation_results = workflow.validation_results
    threshold_tables = {
        name: result.threshold_table for name, result in validation_results.items()
    }
    selected_thresholds = {
        name: result.threshold for name, result in validation_results.items()
    }
    figures = {
        "final_test_confusion_matrix": plot_confusion_matrix(
            final_test_result.metrics,
            title=f"{candidate_name} — final test confusion matrix",
        ),
        "validation_roc_curves": plot_roc_curves(
            prepared.y_validation.to_numpy(),
            validation_probabilities,
        ),
        "validation_precision_recall_curves": plot_precision_recall_curves(
            prepared.y_validation.to_numpy(),
            validation_probabilities,
        ),
        "validation_threshold_metrics": plot_threshold_metrics(
            threshold_tables,
            selected_thresholds,
        ),
        "validation_model_comparison": plot_model_comparison(comparison),
        "random_forest_feature_importance": plot_feature_importance(
            random_forest.feature_names_in_,
            random_forest.feature_importances_,
        ),
        "mlp_learning_curve": plot_learning_curve(
            mlp.training_history["loss"],
            mlp.training_history["val_loss"],
        ),
        "mlp_training_history": plot_training_history(mlp.training_history),
    }
    mlp_configuration = {
        "hidden_layers": [64, 32],
        "activation": "relu",
        "optimizer": "Adam",
        "learning_rate": 0.001,
        "loss": "binary_crossentropy",
        "epochs_max": 100,
        "patience": 10,
        "random_seed": 42,
    }
    metadata = {
        "dataset_path": str(data_path),
        "dataset_rows": len(dataset),
        "target": TARGET_COLUMNS[0],
        "features": NUMERIC_FEATURE_COLUMNS,
        "split": {
            "train_rows": len(prepared.y_train),
            "validation_rows": len(prepared.y_validation),
            "test_rows": len(prepared.y_test),
            "train_cutoff": prepared.train_cutoff_timestamp,
            "validation_start": prepared.validation_start_timestamp,
            "test_start": prepared.split_timestamp,
            "purged_rows": prepared.purged_rows,
            "gap": str(prepared.gap),
        },
        "model_parameters": {
            "logistic_regression": logistic.model.get_params(),
            "random_forest": random_forest.get_params(),
            "mlp": mlp_configuration,
        },
        "candidate_selection": "highest validation PR-AUC; F1 tie-break",
        "mlp_best_epoch": mlp.best_epoch,
        "mlp_best_validation_loss": mlp.best_validation_loss,
    }
    report_path = export_evaluation_report(
        output_dir=output_dir,
        validation_results=validation_results,
        candidate_model=candidate_name,
        final_test_result=final_test_result,
        metadata=metadata,
        figures=figures,
    )
    logger.info(
        "Reports written to %s (Excel workbook: %s)",
        output_dir,
        output_dir / "evaluation_results.xlsx",
    )
    return report_path


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    print(run_evaluation())
