"""Single-command end-to-end pipeline: generate the synthetic dataset, then
run the triage engine against it.

    python run_pipeline.py [--seed 42]

Writes:
  data/factory_telemetry.csv       — the generated (noisy, observed) dataset
  output/root_cause_report.json    — the fixed-schema top-line report
  output/statistical_audit.json    — full statistical workings
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import config
from engine.triage import run_triage_to_files
from generator.generate_dataset import generate_dataset

BASE = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    parser.add_argument("--num-units", type=int, default=config.NUM_UNITS)
    args = parser.parse_args(argv)

    print(f"[1/2] Generating {args.num_units}-unit synthetic dataset (seed={args.seed})...")
    observed, _ = generate_dataset(num_units=args.num_units, seed=args.seed)
    data_path = BASE / "data" / "factory_telemetry.csv"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    observed.to_csv(data_path, index=False)
    print(f"      wrote {data_path}")

    print("[2/2] Running automated root cause triage...")
    try:
        result = run_triage_to_files(
            data_path,
            BASE / "output" / "root_cause_report.json",
            BASE / "output" / "statistical_audit.json",
        )
    except Exception as exc:  # noqa: BLE001 - top-level CLI boundary, re-raised as exit code
        print(f"PIPELINE FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(f"      wrote output/root_cause_report.json")
    print(f"      wrote output/statistical_audit.json")
    print()
    print(f"Primary root cause: {result['report']['primary_root_cause']['category']} "
          f"/ {result['report']['primary_root_cause']['suspect_attribute']} "
          f"(confidence={result['report']['primary_root_cause']['confidence_score']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
