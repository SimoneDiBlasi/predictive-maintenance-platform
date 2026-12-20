import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from ml_service.datasets.constants import (
    IDENTIFIER_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    REQUIRED_COLUMNS,
    TARGET_COLUMNS,
    TIMESTAMP_COLUMN,
    VALID_BINARY_VALUES,
)


def validate_dataset(dataset: pd.DataFrame) -> None:
    """
    Validate a machine telemetry predictive maintenance dataset.

    Args:
        dataset: Dataset to validate.

    Raises:
        TypeError: If the input is not a pandas DataFrame.
        ValueError: If the dataset does not meet the expected requirements.
    """
    if not isinstance(dataset, pd.DataFrame):
        raise TypeError(
            "Invalid dataset type. "
            f"Expected pandas.DataFrame, received {type(dataset).__name__}."
        )

    errors = []

    if dataset.empty:
        raise ValueError(
            "The predictive maintenance dataset is empty. "
            "Expected at least one data record."
        )

    # Validate required columns.
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(dataset.columns))

    if missing_columns:
        errors.append(f"Missing required columns: {', '.join(missing_columns)}.")

    # Validate unexpected columns.
    unexpected_columns = sorted(set(dataset.columns) - set(REQUIRED_COLUMNS))

    if unexpected_columns:
        errors.append(f"Unexpected columns found: {', '.join(unexpected_columns)}.")

    # Stop column-dependent validation if required columns are missing.
    if missing_columns:
        raise ValueError(
            "Predictive maintenance dataset validation failed:\n- "
            + "\n- ".join(errors)
        )

    for column in IDENTIFIER_COLUMNS:
        invalid_identifiers = dataset[column].isna() | dataset[column].astype(
            "string"
        ).str.strip().eq("")

        if invalid_identifiers.any():
            errors.append(
                f"Identifier column '{column}' contains "
                f"{int(invalid_identifiers.sum())} invalid value(s)."
            )

    # Validate missing values.
    missing_values = dataset[REQUIRED_COLUMNS].isnull().sum()
    missing_values = missing_values[missing_values > 0]

    for column, count in missing_values.items():
        errors.append(f"Column '{column}' contains {count} missing value(s).")

    # Validate timestamp values.
    try:
        timestamps = pd.to_datetime(
            dataset[TIMESTAMP_COLUMN],
            errors="coerce",
        )

        invalid_timestamps = timestamps.isnull()

        if invalid_timestamps.any():
            errors.append(
                f"Column '{TIMESTAMP_COLUMN}' contains "
                f"{int(invalid_timestamps.sum())} invalid timestamp(s)."
            )
        else:
            timestamp_data = dataset[IDENTIFIER_COLUMNS].copy()
            timestamp_data[TIMESTAMP_COLUMN] = timestamps
            duplicate_mask = timestamp_data.duplicated(
                subset=[*IDENTIFIER_COLUMNS, TIMESTAMP_COLUMN]
            )

            if duplicate_mask.any():
                duplicated_count = int(duplicate_mask.sum())
                errors.append(
                    f"Machine/timestamp combinations contain "
                    f"{duplicated_count} duplicate timestamp(s)."
                )

            is_unsorted = (
                timestamp_data.groupby(
                    IDENTIFIER_COLUMNS,
                    sort=False,
                )[TIMESTAMP_COLUMN]
                .apply(
                    lambda machine_timestamps: (
                        not machine_timestamps.is_monotonic_increasing
                    )
                )
                .any()
            )

            if is_unsorted:
                errors.append(
                    f"Column '{TIMESTAMP_COLUMN}' must be sorted in "
                    "ascending chronological order for each machine."
                )

    except ValueError, TypeError:
        errors.append(f"Column '{TIMESTAMP_COLUMN}' contains invalid datetime values.")

    # Validate numeric feature columns.
    for column in NUMERIC_FEATURE_COLUMNS:
        if not is_numeric_dtype(dataset[column]):
            errors.append(
                f"Column '{column}' must contain numeric values. "
                f"Received data type: '{dataset[column].dtype}'."
            )
            continue

        # Validate finite numeric values.
        finite_mask = np.isfinite(dataset[column])

        if not finite_mask.all():
            invalid_count = int((~finite_mask).sum())
            invalid_values = dataset.loc[~finite_mask, column].unique()

            errors.append(
                f"Column '{column}' contains {invalid_count} "
                "non-finite value(s): "
                f"{invalid_values[:10].tolist()}."
            )

    for column in TARGET_COLUMNS:
        if not is_numeric_dtype(dataset[column]):
            errors.append(
                f"Target column '{column}' must contain numeric values. "
                f"Received data type: '{dataset[column].dtype}'."
            )

    # Validate binary target values.
    for column in TARGET_COLUMNS:
        invalid_values_mask = ~dataset[column].isin(VALID_BINARY_VALUES)

        if invalid_values_mask.any():
            invalid_values = dataset.loc[invalid_values_mask, column].unique()

            errors.append(
                f"Target column '{column}' contains invalid values: "
                f"{invalid_values[:10].tolist()}. "
                "Expected only 0 (no failure) or 1 (failure). "
                f"Found {int(invalid_values_mask.sum())} invalid record(s)."
            )

    if errors:
        raise ValueError(
            "Predictive maintenance dataset validation failed:\n- "
            + "\n- ".join(errors)
        )
