# MB DigiCoworker — Automated Root Cause Triage

Case study submission: a synthetic-data generator plus a statistical triage
engine that isolates the root cause of a sealant micro-leak failure spike on
the Pune plant's EV battery enclosure line, across the 4M dimensions (Man,
Machine, Material, Method).

## Setup

Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run (single command)

```bash
python run_pipeline.py --seed 42
```

This generates the 1,000-unit dataset (`data/factory_telemetry.csv`) and
runs the triage engine against it, writing:

- `output/root_cause_report.json` — the fixed-schema top-line finding
- `output/statistical_audit.json` — every test run, every p-value (raw and
  multiple-comparison-corrected), and the cleaning report, so the headline
  claim can be checked, not just trusted

The two steps can also be run independently:

```bash
python -m generator.generate_dataset --seed 42 --out data/factory_telemetry.csv
python -m engine.triage --input data/factory_telemetry.csv --report-out output/root_cause_report.json
```

## Tests

```bash
pytest -v
```

Covers the generator (shape, reproducibility, embedded-anomaly detectability,
noise injection) and the engine (schema validation, cleaning/normalization,
and — the core correctness check — that the pipeline recovers the actual
injected root cause and correctly rules out the planted mediator and
confound rather than just reporting whatever correlates most).

## Tech stack

Python, pandas/numpy for data handling, scipy + statsmodels for hypothesis
testing and logistic regression. Chosen because:

- It's a self-contained batch job with no server, no GPU, and no network
  dependency — matches the constraint that this runs on a centralized,
  general-purpose on-premise machine, not edge devices.
- scipy/statsmodels give named, citable statistical tests (Welch's t-test,
  chi-square/Fisher's exact, Benjamini-Hochberg FDR, logistic-regression
  likelihood-ratio tests) instead of hand-rolled heuristics — required for
  the "algorithmic rigor" bar (no `if parameter < X` root-cause logic).

## Architecture

```
config.py                 single source of truth for every distribution
                           parameter, injected-anomaly setting, and
                           statistical threshold (no magic numbers)
generator/
  generate_dataset.py      synthesizes ground truth, then applies
                            data-quality noise to produce the observed CSV
engine/
  schema.py                validates the input before any analysis runs
  cleaning.py               normalizes manually-entered categorical fields;
                            documents every correction/exclusion
  statistics.py             per-feature association tests, multiple-
                            comparison correction, and the conditional/
                            multivariate check that separates cause from
                            symptom
  triage.py                 orchestrates the above into a report + audit
run_pipeline.py             single-command entry point
tests/
```

### Why the dataset is split into "ground truth" and "observed"

`generator.generate_dataset()` builds a clean latent dataset first (used
only by tests, to grade the engine against a known answer), then derives
the noisy "observed" dataset that's actually written to disk and the only
thing the engine is ever allowed to see. This mirrors the real plant: the
engine never gets to see clean data, only what MES/ERP and the IoT layer
actually produce.

### The injected scenario

- **True root cause (MATERIAL):** `BATCH_D104` was manufactured with
  out-of-spec sealant viscosity. Units sealed from this batch fail final
  pressure testing at ~58%, vs. a ~5% baseline elsewhere.
- **Mediator (not a cause):** the same batch's higher viscosity makes the
  dispenser read a slightly higher `dispenser_pressure_psi` as a physical
  side effect. It correlates with failure but is downstream of the real
  cause — conditioning on the batch should make its independent effect
  disappear.
- **Confound (not a cause):** purely by scheduling coincidence, `BATCH_D104`
  was loaded mostly during `OP_SHIFT_B`. Shift has no causal role in the
  simulation; any association with failure is inherited entirely from
  co-occurring with the defective batch.
- **True negatives:** `nozzle_temp_c` and `oven_temp_c` carry no
  association with failure at all — they exist so the engine has to *not*
  flag them, not just find *something*.

This gives the triage engine exactly the discrimination problem the case
study's evaluation rubric asks for: find the real cause, and correctly
explain away the correlated-but-non-causal signals in the same dataset.

### How the engine tells cause from symptom (FR2.5)

1. Every feature (3 continuous machine parameters, plus every category of
   `sealant_batch_id` and `operator_shift_id`) is tested individually with
   a test appropriate to its type — Welch's t-test + Cohen's d for
   continuous features, chi-square/Fisher's exact + Cramér's V for
   categorical ones.
2. All p-values from that full test family are corrected together with
   Benjamini-Hochberg FDR (`config.ALPHA = 0.05`), avoiding false positives
   from testing ~13 hypotheses at once.
3. Every feature that survives correction is a **candidate**. The one with
   the largest (Cohen's-convention-normalized) effect size becomes the
   **primary suspect**.
4. Every other candidate is then tested for **independent explanatory
   power** via a likelihood-ratio test between two nested logistic
   regressions — one with just the primary suspect, one with the primary
   suspect plus the candidate. If adding the candidate doesn't
   significantly improve the model, its univariate association was fully
   explained by co-occurring with the primary suspect: it's reported as a
   ruled-out mediator or confound, with a plain-language explanation
   (including the actual co-occurrence rate for confounds), not silently
   discarded.

### Confidence score (FR2.6)

`confidence = min(0.99, (1 − BH_adjusted_p_value) × normalized_effect_size)`

`normalized_effect_size` scales Cohen's d or Cramér's V against Cohen's
(1988) published "large effect" convention (0.8 and 0.5 respectively) —
a fixed, citable reference point, not a value tuned to make any one
finding look good. Both factors matter: a tiny p-value on a trivial effect
shouldn't read as high confidence, and a large effect measured on too
little evidence to clear significance shouldn't either. The formula and
its inputs are in `engine/statistics.py::compute_confidence_score` and the
audit artifact shows the exact numbers behind every score.

### Method dimension (FR2.4)

The required schema has no data stream for Method (e.g. dispense program
version, work-instruction revision). The engine reports this explicitly —
`dimension_data_gaps` in the audit artifact and a sentence in the report's
`summary` — rather than inventing a Method finding to look complete.

## Constraint mapping (FR3.2)

| Constraint (Section 7 of the case study) | How it's addressed |
|---|---|
| IoT streams near-real-time; MES/ERP batches every 15 minutes | `generator` nulls out `operator_shift_id`/`sealant_batch_id` for the trailing ~2% of units (`config.MES_BATCH_LAG_FRACTION`) to simulate the batch lag. `engine.cleaning` treats these as `UNKNOWN` and excludes them from category-specific tests rather than imputing or crashing. |
| AI logic runs on a centralized on-prem server, not edge | The entire pipeline is a single-process, single-command batch job (`run_pipeline.py`) with no distributed runtime, no GPU, and no cloud service dependency — runs on modest general-purpose compute. |
| Shift/maintenance logs are manually entered and error-prone | `generator` injects realistic typo patterns (case, whitespace, dropped prefix) into `operator_shift_id` (`config.SHIFT_ENTRY_ERROR_RATE`). `engine.cleaning.clean_dataframe` canonicalizes known variants via structural + fuzzy matching before any statistical test runs, and reports every correction it made. |

## Design decisions / non-obvious choices

- **No hardcoded root-cause thresholds anywhere.** Every decision in
  `engine/statistics.py` and `engine/triage.py` is the output of a named
  statistical test or a documented transformation of one — satisfying the
  case study's explicit "not `if parameter < X`" requirement.
- **No silent fallbacks.** `engine/errors.py` defines specific exception
  types (`SchemaValidationError`, `InsufficientDataError`,
  `NoRootCauseIdentifiedError`); the CLI exits non-zero with a specific
  message rather than emitting a plausible-looking but wrong report.
  `NoRootCauseIdentifiedError` is a deliberately distinct, legitimate
  outcome — not every spike has an isolable cause in the available data.
- **Batches are contiguous production blocks, not a random scatter** —
  matches how sealant cartridges are physically consumed on a real line
  (loaded, run until empty, swapped).

## What's out of scope (per the PRD)

Corrective-action recommendation, live/streaming scheduling, a UI, and
real MES/ERP/IoT integration. See "Future Enhancements" in the PRD for the
natural next steps (e.g. scheduling the engine to re-run every 15 minutes
against a trailing window, adding a genuine Method-dimension data source).
