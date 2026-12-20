from dataclasses import dataclass
from math import ceil

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from ml_service.datasets.constants import (
    IDENTIFIER_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    TARGET_COLUMNS,
    TIMESTAMP_COLUMN,
)
from ml_service.datasets.validation import validate_dataset

DEFAULT_LABEL_GAP = pd.Timedelta(hours=24)


@dataclass(frozen=True)
class PreparedDataset:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    preprocessor: Pipeline
    class_weight: dict[int, float]
    train_cutoff_timestamp: pd.Timestamp
    split_timestamp: pd.Timestamp
    gap: pd.Timedelta
    purged_rows: int
    X_validation: pd.DataFrame | None = None
    y_validation: pd.Series | None = None
    validation_start_timestamp: pd.Timestamp | None = None


def prepare_dataset(
    dataset: pd.DataFrame,
    test_size: float = 0.2,
    gap: pd.Timedelta = DEFAULT_LABEL_GAP,
    validation_size: float | None = None,
) -> PreparedDataset:
    """Split by time, optionally reserve validation, and scale train data.

    The default gap follows the ``MachineFailureNext24h`` target semantics.
    If validation_size is supplied, validation is the latest pre-test window;
    gaps are purged between training, validation, and test.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be greater than 0 and less than 1.")

    if validation_size is not None and not 0.0 < validation_size < 1.0:
        raise ValueError("validation_size must be greater than 0 and less than 1.")

    if not isinstance(gap, pd.Timedelta):
        raise TypeError("gap must be a pandas.Timedelta.")

    if pd.isna(gap) or gap < pd.Timedelta(0):
        raise ValueError("gap must be a non-negative duration.")

    validate_dataset(dataset)

    target_column = TARGET_COLUMNS[0]
    ordered_dataset = dataset.copy()
    ordered_dataset[TIMESTAMP_COLUMN] = pd.to_datetime(
        ordered_dataset[TIMESTAMP_COLUMN]
    )
    ordered_dataset = ordered_dataset.sort_values(
        [TIMESTAMP_COLUMN, *IDENTIFIER_COLUMNS],
        kind="stable",
    ).reset_index(drop=True)

    unique_timestamps = (
        ordered_dataset[TIMESTAMP_COLUMN]
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )
    split_index = ceil((1.0 - test_size) * len(unique_timestamps))

    if split_index == 0 or split_index >= len(unique_timestamps):
        raise ValueError(
            "The dataset must contain enough distinct timestamps for "
            "the requested temporal split."
        )

    split_timestamp = unique_timestamps.iloc[split_index]
    test_cutoff_timestamp = split_timestamp - gap
    validation_start_timestamp = None
    validation_mask = pd.Series(False, index=ordered_dataset.index)

    if validation_size is None:
        train_cutoff_timestamp = test_cutoff_timestamp
    else:
        pretest_timestamps = unique_timestamps[
            unique_timestamps < test_cutoff_timestamp
        ].reset_index(drop=True)
        validation_index = ceil((1.0 - validation_size) * len(pretest_timestamps))

        if validation_index == 0 or validation_index >= len(pretest_timestamps):
            raise ValueError(
                "The dataset must contain enough distinct timestamps for "
                "the requested training, validation, and test split."
            )

        validation_start_timestamp = pretest_timestamps.iloc[validation_index]
        train_cutoff_timestamp = validation_start_timestamp - gap
        validation_mask = (
            ordered_dataset[TIMESTAMP_COLUMN] >= validation_start_timestamp
        ) & (ordered_dataset[TIMESTAMP_COLUMN] < test_cutoff_timestamp)

    train_mask = ordered_dataset[TIMESTAMP_COLUMN] < train_cutoff_timestamp
    test_mask = ordered_dataset[TIMESTAMP_COLUMN] >= split_timestamp
    split_masks = {
        "training": train_mask,
        "test": test_mask,
    }

    if validation_size is not None:
        split_masks["validation"] = validation_mask

    assigned_mask = train_mask | validation_mask | test_mask
    purged_mask = ~assigned_mask

    if any(not mask.any() for mask in split_masks.values()):
        raise ValueError(
            "The requested temporal split and gap must leave every "
            "requested split non-empty."
        )

    machine_id_column = IDENTIFIER_COLUMNS[0]
    all_machines = set(ordered_dataset[machine_id_column].unique())
    for split_name, mask in split_masks.items():
        split_machines = set(ordered_dataset.loc[mask, machine_id_column].unique())

        if split_machines != all_machines:
            raise ValueError(
                f"Every machine must be represented in the {split_name} "
                "set for this global temporal split."
            )

    features_train = ordered_dataset.loc[train_mask, NUMERIC_FEATURE_COLUMNS]
    features_test = ordered_dataset.loc[test_mask, NUMERIC_FEATURE_COLUMNS]
    y_train = ordered_dataset.loc[train_mask, target_column].astype(int)
    y_test = ordered_dataset.loc[test_mask, target_column].astype(int)
    features_validation = None
    y_validation = None

    if validation_size is not None:
        features_validation = ordered_dataset.loc[
            validation_mask,
            NUMERIC_FEATURE_COLUMNS,
        ]
        y_validation = ordered_dataset.loc[
            validation_mask,
            target_column,
        ].astype(int)

    expected_classes = np.array([0, 1])

    labels_by_split = {
        "training": y_train,
        "test": y_test,
    }

    if y_validation is not None:
        labels_by_split["validation"] = y_validation

    for split_name, labels in labels_by_split.items():
        if not np.array_equal(np.unique(labels), expected_classes):
            raise ValueError(
                f"The {split_name} split must contain both target classes (0 and 1)."
            )

    weights = compute_class_weight(
        class_weight="balanced",
        classes=expected_classes,
        y=y_train.to_numpy(),
    )
    class_weight = {
        int(class_value): float(weight)
        for class_value, weight in zip(
            expected_classes,
            weights,
            strict=True,
        )
    }

    preprocessor = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )
    X_train = pd.DataFrame(
        preprocessor.fit_transform(features_train),
        columns=NUMERIC_FEATURE_COLUMNS,
        index=features_train.index,
    )
    X_test = pd.DataFrame(
        preprocessor.transform(features_test),
        columns=NUMERIC_FEATURE_COLUMNS,
        index=features_test.index,
    )
    X_validation = None

    if features_validation is not None:
        X_validation = pd.DataFrame(
            preprocessor.transform(features_validation),
            columns=NUMERIC_FEATURE_COLUMNS,
            index=features_validation.index,
        )

    if not X_train.index.equals(y_train.index):
        raise RuntimeError("Training feature and target indices do not match.")

    if not X_test.index.equals(y_test.index):
        raise RuntimeError("Test feature and target indices do not match.")

    if (
        X_validation is not None
        and y_validation is not None
        and not X_validation.index.equals(y_validation.index)
    ):
        raise RuntimeError("Validation feature and target indices do not match.")

    return PreparedDataset(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        preprocessor=preprocessor,
        class_weight=class_weight,
        train_cutoff_timestamp=train_cutoff_timestamp,
        split_timestamp=split_timestamp,
        gap=gap,
        purged_rows=int(purged_mask.sum()),
        X_validation=X_validation,
        y_validation=y_validation,
        validation_start_timestamp=validation_start_timestamp,
    )
