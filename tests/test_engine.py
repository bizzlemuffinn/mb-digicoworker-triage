import numpy as np
import pandas as pd
import pytest

import config
from engine.cleaning import clean_dataframe, UNKNOWN
from engine.errors import SchemaValidationError
from engine.schema import validate_schema
from engine.triage import run_triage
from generator.generate_dataset import generate_dataset


def _valid_minimal_df():
    return pd.DataFrame({
        "unit_id": ["UNIT_0000", "UNIT_0001"],
        "dispenser_pressure_psi": [45.0, 46.0],
        "nozzle_temp_c": [185.0, 186.0],
        "oven_temp_c": [150.0, 151.0],
        "operator_shift_id": ["OP_SHIFT_A", "OP_SHIFT_B"],
        "sealant_batch_id": ["BATCH_A101", "BATCH_B102"],
        "pressure_test_result": ["PASS", "FAIL"],
    })


def test_schema_validation_passes_on_well_formed_data():
    validate_schema(_valid_minimal_df())  # should not raise


def test_schema_validation_raises_on_missing_column():
    df = _valid_minimal_df().drop(columns=["oven_temp_c"])
    with pytest.raises(SchemaValidationError, match="oven_temp_c"):
        validate_schema(df)


def test_schema_validation_raises_on_null_outcome():
    df = _valid_minimal_df()
    df.loc[0, "pressure_test_result"] = None
    with pytest.raises(SchemaValidationError, match="pressure_test_result"):
        validate_schema(df)


def test_schema_validation_raises_on_invalid_outcome_value():
    df = _valid_minimal_df()
    df.loc[0, "pressure_test_result"] = "MAYBE"
    with pytest.raises(SchemaValidationError, match="MAYBE"):
        validate_schema(df)


def test_cleaning_normalizes_known_shift_typo_variants():
    df = _valid_minimal_df().reindex(range(5)).ffill()
    df["operator_shift_id"] = ["op_shift_a", " OP_SHIFT_B ", "SHIFT_C", "OP_SHIFT_A", None]
    df["sealant_batch_id"] = ["BATCH_A101"] * 5
    cleaned, report = clean_dataframe(df)
    assert list(cleaned["operator_shift_id"]) == [
        "OP_SHIFT_A", "OP_SHIFT_B", "OP_SHIFT_C", "OP_SHIFT_A", UNKNOWN,
    ]
    assert report.corrected_counts["operator_shift_id"] == 3
    assert report.missing_counts["operator_shift_id"] == 1


def test_cleaning_marks_unresolvable_values_as_unknown_not_dropped():
    df = _valid_minimal_df().iloc[:1].copy()
    df["operator_shift_id"] = ["COMPLETELY_UNRELATED_TEXT"]
    df["sealant_batch_id"] = ["BATCH_A101"]
    cleaned, report = clean_dataframe(df)
    assert len(cleaned) == 1  # row retained, not dropped
    assert cleaned["operator_shift_id"].iloc[0] == UNKNOWN
    assert report.unresolved_counts["operator_shift_id"] == 1


def test_report_matches_required_schema_exactly():
    observed, _ = generate_dataset(seed=config.DEFAULT_SEED)
    result = run_triage(observed)
    report = result["report"]

    assert set(report.keys()) == {"total_units_analyzed", "failure_rate_percentage", "primary_root_cause"}
    assert isinstance(report["total_units_analyzed"], int)
    assert isinstance(report["failure_rate_percentage"], float)

    root_cause = report["primary_root_cause"]
    assert set(root_cause.keys()) == {"category", "suspect_attribute", "confidence_score", "summary"}
    assert root_cause["category"] in {"MATERIAL", "MACHINE", "MAN", "METHOD"}
    assert isinstance(root_cause["suspect_attribute"], str)
    assert 0.0 <= root_cause["confidence_score"] <= 1.0
    assert isinstance(root_cause["summary"], str) and len(root_cause["summary"]) > 0


def test_full_pipeline_identifies_the_true_injected_root_cause():
    observed, _ = generate_dataset(seed=config.DEFAULT_SEED)
    result = run_triage(observed)
    root_cause = result["report"]["primary_root_cause"]

    assert root_cause["category"] == config.DEFECT_DIMENSION
    assert root_cause["suspect_attribute"] == config.DEFECT_BATCH
    assert root_cause["confidence_score"] > 0.5


def test_pipeline_rules_out_mediator_and_confound_not_just_finds_top_correlation():
    observed, _ = generate_dataset(seed=config.DEFAULT_SEED)
    result = run_triage(observed)
    ruled_out_features = [r["feature"] for r in result["audit"]["ruled_out_signals"]]

    # dispenser_pressure_psi (mediator) and operator_shift_id=OP_SHIFT_B (confound)
    # should both surface as investigated correlates, not the primary cause,
    # and must not be reported as the primary_root_cause.
    assert result["report"]["primary_root_cause"]["suspect_attribute"] != "dispenser_pressure_psi"
    assert result["report"]["primary_root_cause"]["suspect_attribute"] != config.DEFECT_BATCH_SHIFT_BIAS
    classifications = {r["feature"]: r["classification"] for r in result["audit"]["ruled_out_signals"]}
    non_causal = {f: c for f, c in classifications.items() if c in ("MEDIATOR", "CONFOUND")}
    assert len(non_causal) > 0, f"expected at least one mediator/confound ruled out, got: {classifications}"


def test_method_dimension_gap_is_reported_explicitly():
    observed, _ = generate_dataset(seed=config.DEFAULT_SEED)
    result = run_triage(observed)
    gaps = result["audit"]["dimension_data_gaps"]
    assert any(g["dimension"] == "METHOD" for g in gaps)
    assert "METHOD" in result["report"]["primary_root_cause"]["summary"]


def test_multiple_comparison_correction_applied_to_every_test():
    observed, _ = generate_dataset(seed=config.DEFAULT_SEED)
    result = run_triage(observed)
    for test in result["audit"]["all_association_tests"]:
        assert "adjusted_p_value" in test
        assert test["adjusted_p_value"] >= test["p_value"] - 1e-9  # BH-adjusted p >= raw p
