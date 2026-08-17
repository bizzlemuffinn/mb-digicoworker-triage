"""Input schema definition and validation for the triage engine.

FR2.1: the dataset is validated against a defined schema before any
analysis runs. Failures are loud and specific — never a silent skip.
"""

from __future__ import annotations

import pandas as pd

import config
from engine.errors import SchemaValidationError

REQUIRED_COLUMNS = {
    "unit_id": "object",
    "dispenser_pressure_psi": "float",
    "nozzle_temp_c": "float",
    "oven_temp_c": "float",
    "operator_shift_id": "object",
    "sealant_batch_id": "object",
    "pressure_test_result": "object",
}

VALID_TEST_RESULTS = {"PASS", "FAIL"}


def validate_schema(df: pd.DataFrame) -> None:
    """Raise SchemaValidationError with a specific message on any violation.

    Checks, in order:
      1. Required columns are all present.
      2. The dataset is non-empty.
      3. pressure_test_result is never null (it's the outcome variable —
         analysis cannot proceed without it) and only contains PASS/FAIL
         once non-null.
    """
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise SchemaValidationError(
            f"Dataset is missing required column(s): {sorted(missing)}. "
            f"Expected schema: {sorted(REQUIRED_COLUMNS)}."
        )

    if len(df) == 0:
        raise SchemaValidationError("Dataset contains zero rows; nothing to analyze.")

    if df["pressure_test_result"].isna().any():
        n_missing = int(df["pressure_test_result"].isna().sum())
        raise SchemaValidationError(
            f"pressure_test_result is null for {n_missing} row(s). This is the "
            "quality-gate outcome and is required for every unit; a missing "
            "test result is a data pipeline defect, not something the engine "
            "can impute."
        )

    bad_values = set(df["pressure_test_result"].unique()) - VALID_TEST_RESULTS
    if bad_values:
        raise SchemaValidationError(
            f"pressure_test_result contains unexpected value(s): {sorted(bad_values)}. "
            f"Only {sorted(VALID_TEST_RESULTS)} are valid."
        )

    for feature in config.CONTINUOUS_FEATURES:
        if not pd.api.types.is_numeric_dtype(df[feature]):
            raise SchemaValidationError(
                f"Column '{feature}' must be numeric; got dtype {df[feature].dtype}."
            )
