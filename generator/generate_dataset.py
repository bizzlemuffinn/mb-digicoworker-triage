"""Synthetic factory telemetry generator for the EV battery enclosure line.

Produces a 1,000-unit dataset spanning IoT machine telemetry, MES/ERP
operational data, and quality-system results, with one injected MATERIAL
root cause (a defective sealant batch), a mediator, a confound, and
realistic data-quality noise (manual entry errors, MES batch lag,
sensor dropout).

Two views of the data exist internally:
  * "ground truth" — the latent, noise-free values used to compute each
    unit's true fail probability. This never ships to the triage engine;
    it exists only so tests can grade the engine against a known answer.
  * "observed"      — the ground truth with data-quality noise applied.
    This is the only thing written to disk and the only thing the engine
    is allowed to see, matching the plant's real data conditions.

Run as a script: `python -m generator.generate_dataset [--seed N] [--out PATH]`
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config


def _assign_batches(rng: np.random.Generator, num_units: int) -> np.ndarray:
    """Assign sealant_batch_id as contiguous production-order blocks.

    Cartridges are consumed sequentially on the real line, so each batch
    occupies a contiguous run of unit indices, not a random scatter.
    Block order is shuffled per run (seeded) so the defective batch's
    position in the sequence isn't fixed to one spot.
    """
    batches = list(config.BATCH_PROPORTIONS.keys())
    proportions = np.array([config.BATCH_PROPORTIONS[b] for b in batches])
    if not np.isclose(proportions.sum(), 1.0):
        raise ValueError(
            f"config.BATCH_PROPORTIONS must sum to 1.0, got {proportions.sum():.4f}"
        )

    block_sizes = np.floor(proportions * num_units).astype(int)
    remainder = num_units - block_sizes.sum()
    # Distribute any rounding remainder to the largest blocks, deterministically.
    for i in np.argsort(-proportions)[:remainder]:
        block_sizes[i] += 1
    assert block_sizes.sum() == num_units

    order = rng.permutation(len(batches))
    batch_id = np.empty(num_units, dtype=object)
    cursor = 0
    for i in order:
        size = block_sizes[i]
        batch_id[cursor:cursor + size] = batches[i]
        cursor += size
    return batch_id


def _assign_shifts(rng: np.random.Generator, batch_id: np.ndarray) -> np.ndarray:
    """Assign operator_shift_id, biased toward the defect batch's shift.

    Units sealed from the defective batch draw the biased shift with
    probability DEFECT_BATCH_SHIFT_BIAS_STRENGTH; all other units draw
    uniformly at random. Shift has no direct role in fail probability —
    any association it shows with failure is entirely inherited from
    co-occurring with the defective batch (a confound).
    """
    n = len(batch_id)
    shift_id = np.empty(n, dtype=object)
    is_defect = batch_id == config.DEFECT_BATCH

    uniform_draws = rng.choice(config.SHIFTS, size=n)
    biased_draws = rng.choice(
        config.SHIFTS,
        size=n,
        p=_biased_shift_distribution(),
    )
    shift_id[:] = np.where(is_defect, biased_draws, uniform_draws)
    return shift_id


def _biased_shift_distribution() -> list[float]:
    other_shifts = [s for s in config.SHIFTS if s != config.DEFECT_BATCH_SHIFT_BIAS]
    remaining = 1.0 - config.DEFECT_BATCH_SHIFT_BIAS_STRENGTH
    per_other = remaining / len(other_shifts)
    return [
        config.DEFECT_BATCH_SHIFT_BIAS_STRENGTH if s == config.DEFECT_BATCH_SHIFT_BIAS else per_other
        for s in config.SHIFTS
    ]


def _generate_ground_truth(rng: np.random.Generator, num_units: int) -> pd.DataFrame:
    unit_id = np.array([f"UNIT_{i:04d}" for i in range(num_units)])

    batch_id = _assign_batches(rng, num_units)
    shift_id = _assign_shifts(rng, batch_id)
    is_defect = batch_id == config.DEFECT_BATCH

    dispenser_pressure = rng.normal(
        loc=config.DISPENSER_PRESSURE_MEAN_PSI + is_defect * config.DEFECT_BATCH_PRESSURE_SHIFT_PSI,
        scale=config.DISPENSER_PRESSURE_SD_PSI,
        size=num_units,
    )
    nozzle_temp = rng.normal(config.NOZZLE_TEMP_MEAN_C, config.NOZZLE_TEMP_SD_C, num_units)
    oven_temp = rng.normal(config.OVEN_TEMP_MEAN_C, config.OVEN_TEMP_SD_C, num_units)

    fail_prob = np.where(is_defect, config.DEFECT_BATCH_FAIL_RATE, config.BASELINE_FAIL_RATE)
    fails = rng.random(num_units) < fail_prob
    pressure_test_result = np.where(fails, "FAIL", "PASS")

    return pd.DataFrame({
        "unit_id": unit_id,
        "production_sequence": np.arange(num_units),
        "dispenser_pressure_psi": dispenser_pressure,
        "nozzle_temp_c": nozzle_temp,
        "oven_temp_c": oven_temp,
        "operator_shift_id": shift_id,
        "sealant_batch_id": batch_id,
        "pressure_test_result": pressure_test_result,
    })


_SHIFT_TYPO_TEMPLATES = [
    lambda s: s.lower(),
    lambda s: f" {s} ",
    lambda s: s.replace("OP_", ""),
    lambda s: s.replace("_", ""),
]


def _apply_shift_entry_errors(rng: np.random.Generator, shift_col: pd.Series) -> pd.Series:
    """Simulate manual-entry typos a shift supervisor might key into the ERP."""
    corrupted = shift_col.copy()
    n_errors = int(round(len(shift_col) * config.SHIFT_ENTRY_ERROR_RATE))
    error_idx = rng.choice(len(shift_col), size=n_errors, replace=False)
    template_choices = rng.integers(0, len(_SHIFT_TYPO_TEMPLATES), size=n_errors)
    for pos, template_i in zip(error_idx, template_choices):
        corrupted.iat[pos] = _SHIFT_TYPO_TEMPLATES[template_i](corrupted.iat[pos])
    return corrupted


def _apply_mes_batch_lag(df: pd.DataFrame) -> pd.DataFrame:
    """Null out MES/ERP fields for the most recent units, simulating the
    15-minute batch-update lag: IoT telemetry and quality results exist for
    these units, but the operational-systems record hasn't posted yet.
    """
    n = len(df)
    n_lagged = int(round(n * config.MES_BATCH_LAG_FRACTION))
    if n_lagged == 0:
        return df
    df = df.copy()
    tail_idx = df.index[-n_lagged:]
    df.loc[tail_idx, ["operator_shift_id", "sealant_batch_id"]] = np.nan
    return df


def _apply_sensor_dropout(rng: np.random.Generator, df: pd.DataFrame) -> pd.DataFrame:
    """Simulate occasional IoT sensor dropout as missing continuous readings."""
    df = df.copy()
    for feature in config.CONTINUOUS_FEATURES:
        dropout_mask = rng.random(len(df)) < config.SENSOR_DROPOUT_RATE
        df.loc[dropout_mask, feature] = np.nan
    return df


def generate_dataset(
    num_units: int = config.NUM_UNITS,
    seed: int = config.DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate (observed_df, ground_truth_df) for the given seed.

    observed_df is what the triage engine consumes: noisy, incomplete,
    exactly what would come off the plant's real systems.
    ground_truth_df is the clean latent data — used only by tests to check
    the engine found the actual injected cause.
    """
    rng = np.random.default_rng(seed)
    ground_truth = _generate_ground_truth(rng, num_units)

    observed = ground_truth.copy()
    observed["operator_shift_id"] = _apply_shift_entry_errors(rng, observed["operator_shift_id"])
    observed = _apply_mes_batch_lag(observed)
    observed = _apply_sensor_dropout(rng, observed)

    return observed, ground_truth


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    parser.add_argument("--num-units", type=int, default=config.NUM_UNITS)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "factory_telemetry.csv",
    )
    args = parser.parse_args(argv)

    observed, _ = generate_dataset(num_units=args.num_units, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    observed.to_csv(args.out, index=False)

    fail_rate = (observed["pressure_test_result"] == "FAIL").mean() * 100
    print(f"Wrote {len(observed)} units to {args.out}")
    print(f"Observed failure rate: {fail_rate:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
