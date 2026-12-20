import json
import logging
from pathlib import Path

import pandas as pd
import pytest

from ml_service.datasets.constants import NUMERIC_FEATURE_COLUMNS
from ml_service.evaluation import runner
from ml_service.models.neural_network import train_mlp_classifier
from ml_service.models.random_forest import create_random_forest_model


def _small_dataset() -> pd.DataFrame:
    rows = []
    timestamps = pd.date_range("2025-01-01", periods=100, freq="h")

    for machine_index, machine_id in enumerate(("M001", "M002")):
        failure_indices = {6, 45, 80} if machine_index == 0 else {7, 46, 81}
        for timestamp_index, timestamp in enumerate(timestamps):
            value = float(timestamp_index + machine_index)
            rows.append(
                {
                    "MachineId": machine_id,
                    "Timestamp": timestamp,
                    **{
                        feature: value + feature_index
                        for feature_index, feature in enumerate(NUMERIC_FEATURE_COLUMNS)
                    },
                    "MachineFailureNext24h": int(timestamp_index in failure_indices),
                }
            )

    return pd.DataFrame(rows)


def test_runner_writes_validation_comparison_and_final_test_report(
    tmp_path: Path,
    monkeypatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    dataset_path = tmp_path / "telemetry.csv"
    output_dir = tmp_path / "evaluation"
    _small_dataset().to_csv(dataset_path, index=False)
    monkeypatch.setattr(
        runner,
        "create_random_forest_model",
        lambda: create_random_forest_model(
            n_estimators=10,
            n_jobs=1,
        ),
    )
    monkeypatch.setattr(
        runner,
        "train_mlp_classifier",
        lambda prepared: train_mlp_classifier(
            prepared,
            max_epochs=3,
            patience=2,
        ),
    )

    caplog.set_level(logging.INFO, logger=runner.__name__)
    report_path = runner.run_evaluation(dataset_path, output_dir)

    metrics = pd.read_csv(output_dir / "metrics.csv")
    comparison = pd.read_csv(output_dir / "model_comparison.csv")
    metadata = json.loads(
        (output_dir / "evaluation_metadata.json").read_text(encoding="utf-8")
    )

    assert report_path.is_file()
    assert set(metrics["phase"]) == {"validation", "test"}
    assert (metrics["phase"] == "validation").sum() == 3
    assert (metrics["phase"] == "test").sum() == 1
    assert set(comparison["model_name"]) == {
        "logistic_regression",
        "random_forest",
        "mlp",
    }
    assert metadata["threshold_selection"] == "maximum validation F1"
    assert metadata["model_selection"] == "validation PR-AUC, F1 tie-break"
    assert len(list(output_dir.glob("*.png"))) == 8
    assert len(list(output_dir.glob("thresholds_*.csv"))) == 3
    assert "Training Logistic Regression" in caplog.text
    assert "Training Random Forest" in caplog.text
    assert "Training TensorFlow MLP" in caplog.text
    assert "evaluating it on test once" in caplog.text
