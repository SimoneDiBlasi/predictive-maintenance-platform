DATASET_NAME = "Machine Telemetry (100 Machines)"
DATASET_FILENAME = "machine_telemetry_100_machines_30_days.csv"

IDENTIFIER_COLUMNS = [
    "MachineId",
]

TIMESTAMP_COLUMN = "Timestamp"

NUMERIC_FEATURE_COLUMNS = [
    "Temperature_C",
    "Vibration_mm_s",
    "RotationalSpeed_RPM",
    "Load_Percent",
    "Pressure_bar",
    "Current_A",
    "OperatingHours",
]

FEATURE_COLUMNS = [
    TIMESTAMP_COLUMN,
    *NUMERIC_FEATURE_COLUMNS,
]

TARGET_COLUMNS = [
    "MachineFailureNext24h",
]

REQUIRED_COLUMNS = [
    *IDENTIFIER_COLUMNS,
    *FEATURE_COLUMNS,
    *TARGET_COLUMNS,
]

VALID_BINARY_VALUES = {0, 1}
