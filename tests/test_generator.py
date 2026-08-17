import numpy as np
import pandas as pd
import pytest
from scipy import stats

import config
from generator.generate_dataset import generate_dataset


def test_batch_proportions_sum_to_one():
    assert config.BATCH_PROPORTIONS[config.DEFECT_BATCH]  # sanity: defect batch is configured
    assert np.isclose(sum(config.BATCH_PROPORTIONS.values()), 1.0)


def test_dataset_shape_and_columns():
    observed, _ = generate_dataset(seed=1)
    assert len(observed) == config.NUM_UNITS
    expected_columns = {
        "unit_id", "dispenser_pressure_psi", "nozzle_temp_c", "oven_temp_c",
        "operator_shift_id", "sealant_batch_id", "pressure_test_result",
    }
    assert expected_columns.issubset(set(observed.columns))


def test_reproducible_given_fixed_seed():
    a, _ = generate_dataset(seed=7)
    b, _ = generate_dataset(seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_different_seeds_differ():
    a, _ = generate_dataset(seed=1)
    b, _ = generate_dataset(seed=2)
    assert not a["dispenser_pressure_psi"].equals(b["dispenser_pressure_psi"])


def test_aggregate_failure_rate_is_plausible_given_stated_spike():
    observed, _ = generate_dataset(seed=config.DEFAULT_SEED)
    fail_rate = (observed["pressure_test_result"] == "FAIL").mean()
    # Case study reports a 15% spike; the injected anomaly should land the
    # aggregate rate in a realistic neighborhood of that, not exactly on it.
    assert 0.08 <= fail_rate <= 0.25


def test_injected_anomaly_is_statistically_detectable_in_ground_truth():
    _, ground_truth = generate_dataset(seed=config.DEFAULT_SEED)
    contingency = pd.crosstab(
        ground_truth["sealant_batch_id"] == config.DEFECT_BATCH,
        ground_truth["pressure_test_result"],
    )
    chi2, p_value, _, _ = stats.chi2_contingency(contingency)
    assert p_value < 0.001, "defect batch should be strongly, detectably associated with FAIL"

    defect_fail_rate = ground_truth.loc[
        ground_truth["sealant_batch_id"] == config.DEFECT_BATCH, "pressure_test_result"
    ].eq("FAIL").mean()
    other_fail_rate = ground_truth.loc[
        ground_truth["sealant_batch_id"] != config.DEFECT_BATCH, "pressure_test_result"
    ].eq("FAIL").mean()
    assert defect_fail_rate > other_fail_rate * 2


def test_confound_and_mediator_are_present_but_not_ground_truth_causal():
    _, ground_truth = generate_dataset(seed=config.DEFAULT_SEED)
    defect_rows = ground_truth[ground_truth["sealant_batch_id"] == config.DEFECT_BATCH]

    # Mediator: dispenser pressure should be measurably elevated on defect-batch units.
    other_rows = ground_truth[ground_truth["sealant_batch_id"] != config.DEFECT_BATCH]
    assert defect_rows["dispenser_pressure_psi"].mean() > other_rows["dispenser_pressure_psi"].mean() + 1.0

    # Confound: the defect batch should skew toward its biased shift well above uniform (1/3).
    biased_share = (defect_rows["operator_shift_id"] == config.DEFECT_BATCH_SHIFT_BIAS).mean()
    assert biased_share > 0.5


def test_manual_entry_errors_present_in_observed_shift_field():
    observed, _ = generate_dataset(seed=config.DEFAULT_SEED)
    non_null = observed["operator_shift_id"].dropna()
    non_canonical = non_null[~non_null.isin(config.SHIFTS)]
    assert len(non_canonical) > 0


def test_mes_batch_lag_nulls_present_on_tail_units():
    observed, _ = generate_dataset(seed=config.DEFAULT_SEED)
    assert observed["sealant_batch_id"].isna().sum() > 0
    assert observed["operator_shift_id"].isna().sum() > 0
    # The lag applies to the most recent (tail) units in production order.
    n_lagged = int(round(len(observed) * config.MES_BATCH_LAG_FRACTION))
    tail = observed.iloc[-n_lagged:]
    assert tail["sealant_batch_id"].isna().all()


def test_sensor_dropout_present_in_continuous_fields():
    observed, _ = generate_dataset(seed=config.DEFAULT_SEED)
    total_missing = sum(observed[f].isna().sum() for f in config.CONTINUOUS_FEATURES)
    assert total_missing > 0
