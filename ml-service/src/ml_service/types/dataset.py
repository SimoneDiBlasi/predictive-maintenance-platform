from typing import TypedDict


class TimestampRange(TypedDict):
    start: str
    end: str


class DatasetSummary(TypedDict):
    dataset_name: str
    records: int
    columns: int
    identifier_columns: list[str]
    feature_columns: list[str]
    target_columns: list[str]
    target_distribution: dict[str, dict[int, int]]
    missing_values: dict[str, int]
    timestamp_range: TimestampRange
    machines: int
