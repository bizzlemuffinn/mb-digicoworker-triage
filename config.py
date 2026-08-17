"""Centralized configuration for the MB DigiCoworker Automated Root Cause Triage module.

Every tunable constant used by the data generator or the triage engine lives
here. Nothing in generator/ or engine/ should contain a bare numeric literal
that isn't a pure arithmetic/index detail — if it's a modeling decision or a
statistical parameter, it belongs in this file, documented with its
real-world justification. This satisfies the "no magic numbers" /
maintainability requirement and makes the ground-truth root cause auditable
in one place.
"""

# ---------------------------------------------------------------------------
# Dataset size & reproducibility
# ---------------------------------------------------------------------------
NUM_UNITS = 1000
DEFAULT_SEED = 42

# ---------------------------------------------------------------------------
# Baseline machine telemetry (IoT logs) — modeled as independent normal
# distributions around typical two-component sealant dispensing parameters
# for an EV battery enclosure line.
# ---------------------------------------------------------------------------
DISPENSER_PRESSURE_MEAN_PSI = 45.0
DISPENSER_PRESSURE_SD_PSI = 1.5

NOZZLE_TEMP_MEAN_C = 185.0
NOZZLE_TEMP_SD_C = 3.0

OVEN_TEMP_MEAN_C = 150.0
OVEN_TEMP_SD_C = 2.5

CONTINUOUS_FEATURES = [
    "dispenser_pressure_psi",
    "nozzle_temp_c",
    "oven_temp_c",
]

# ---------------------------------------------------------------------------
# Operational systems (MES/ERP logs)
# ---------------------------------------------------------------------------
SHIFTS = ["OP_SHIFT_A", "OP_SHIFT_B", "OP_SHIFT_C"]

# Sealant cartridges are consumed sequentially on the line (a cartridge is
# loaded, run until empty, then swapped) so each batch covers a contiguous
# run of units in production order, not a random scatter.
SEALANT_BATCHES = [
    "BATCH_A101", "BATCH_B102", "BATCH_C103", "BATCH_D104",
    "BATCH_E105", "BATCH_F106", "BATCH_G107", "BATCH_H108",
]

# Relative share of the 1000-unit run consumed from each batch. Must sum to
# 1.0 — enforced by a test. Deliberately uneven (real cartridge yields vary).
BATCH_PROPORTIONS = {
    "BATCH_A101": 0.11,
    "BATCH_B102": 0.13,
    "BATCH_C103": 0.10,
    "BATCH_D104": 0.18,
    "BATCH_E105": 0.12,
    "BATCH_F106": 0.09,
    "BATCH_G107": 0.14,
    "BATCH_H108": 0.13,
}

CATEGORICAL_FEATURES = ["sealant_batch_id", "operator_shift_id"]

# ---------------------------------------------------------------------------
# Injected root cause — ground truth used to grade the triage engine.
#
# MATERIAL root cause: BATCH_D104 was manufactured with out-of-spec
# viscosity, causing uneven sealant bridging at the enclosure seam and a
# much higher pressure-test leak rate.
# ---------------------------------------------------------------------------
DEFECT_BATCH = "BATCH_D104"
DEFECT_DIMENSION = "MATERIAL"

BASELINE_FAIL_RATE = 0.05       # normal shop-floor leak rate for a healthy batch
DEFECT_BATCH_FAIL_RATE = 0.58   # leak rate for units sealed from the defective batch

# MEDIATOR: the defect batch's higher viscosity also makes the dispenser
# read a slightly elevated pressure as a physical side effect of the same
# root cause. It is real and downstream, not independently causal — the
# engine is expected to detect the correlation but rule it out as a
# mediator once conditioned on sealant_batch_id.
DEFECT_BATCH_PRESSURE_SHIFT_PSI = 2.2

# CONFOUND: purely by production-scheduling coincidence, the defective
# batch's cartridges were loaded mostly during OP_SHIFT_B. Shift has no
# causal effect on fail probability in this model — any association is
# entirely inherited from co-occurring with the defective batch, and should
# vanish once the engine conditions on sealant_batch_id.
DEFECT_BATCH_SHIFT_BIAS = "OP_SHIFT_B"
DEFECT_BATCH_SHIFT_BIAS_STRENGTH = 0.75  # P(shift == biased shift | defect batch)

# ---------------------------------------------------------------------------
# Real-world data-quality conditions (Section 7 constraints)
# ---------------------------------------------------------------------------
# Manual shift-log keying errors by supervisors (case-mixing, stray
# whitespace, dropped prefixes). Applied only to operator_shift_id, since
# sealant_batch_id is barcode-scanned rather than hand-typed.
SHIFT_ENTRY_ERROR_RATE = 0.03

# Fraction of the most recent units (tail of the production sequence) whose
# MES/ERP fields have not yet landed because of the 15-minute batch-update
# lag — those units have IoT telemetry and quality results, but MES fields
# are null.
MES_BATCH_LAG_FRACTION = 0.02

# Occasional IoT sensor dropout producing a missing telemetry reading.
SENSOR_DROPOUT_RATE = 0.01

# ---------------------------------------------------------------------------
# Engine statistical configuration
# ---------------------------------------------------------------------------
ALPHA = 0.05                 # significance level, pre multiple-comparison correction
FDR_METHOD = "fdr_bh"        # Benjamini-Hochberg false discovery rate correction

# Effect-size references used only to normalize confidence scores onto
# [0, 1] — these are Cohen's (1988) standard "large effect" conventions,
# not per-finding hardcoded thresholds. See engine/statistics.py.
COHENS_D_LARGE_EFFECT_REFERENCE = 0.8
CRAMERS_V_LARGE_EFFECT_REFERENCE = 0.5

MIN_EXPECTED_CELL_COUNT_FOR_CHI2 = 5  # below this, fall back to Fisher's exact test

# 4M dimensions this dataset can and cannot evaluate, given the required
# schema. METHOD has no corresponding data stream — the engine must report
# this gap explicitly (FR2.4) rather than fabricate a finding.
DIMENSION_FEATURE_MAP = {
    "MACHINE": CONTINUOUS_FEATURES,
    "MATERIAL": ["sealant_batch_id"],
    "MAN": ["operator_shift_id"],
    "METHOD": [],  # no data stream available (e.g. dispense program version, work-instruction revision)
}
