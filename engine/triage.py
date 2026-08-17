"""Automated Root Cause Triage engine.

Orchestrates: schema validation -> cleaning -> per-feature association
testing across the 4M dimensions -> multiple-comparison correction ->
conditional/multivariate check to separate the true root cause from
correlated symptoms -> confidence scoring -> report generation.

Produces two artifacts:
  * root_cause_report.json   — the fixed-schema top-line report (FR2.7).
  * statistical_audit.json   — every test run, every p-value (raw and
    corrected), every conditional check, and the cleaning report, so the
    headline finding can be checked rather than just trusted (Auditability
    NFR).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config
from engine.cleaning import clean_dataframe, UNKNOWN
from engine.errors import InsufficientDataError, NoRootCauseIdentifiedError, TriageError
from engine.schema import validate_schema
from engine.statistics import (
    AssociationResult,
    apply_multiple_comparison_correction,
    compute_confidence_score,
    conditional_independence_test,
    effect_size_strength_ratio,
    test_categorical_category_vs_rest,
    test_categorical_feature_overall,
    test_continuous_feature,
)


def _run_all_association_tests(df: pd.DataFrame) -> tuple[list[AssociationResult], list[dict]]:
    """Run every FR2.3 test this dataset supports. Returns (results, skipped)
    where `skipped` records tests that could not be run and why (e.g. a
    category with too few observations after cleaning) — surfaced in the
    audit artifact rather than silently dropped.
    """
    results: list[AssociationResult] = []
    skipped: list[dict] = []

    for feature in config.CONTINUOUS_FEATURES:
        try:
            results.append(test_continuous_feature(df, feature, dimension="MACHINE"))
        except InsufficientDataError as exc:
            skipped.append({"feature": feature, "reason": str(exc)})

    try:
        results.append(test_categorical_feature_overall(df, "sealant_batch_id", dimension="MATERIAL"))
    except InsufficientDataError as exc:
        skipped.append({"feature": "sealant_batch_id (overall)", "reason": str(exc)})

    try:
        results.append(test_categorical_feature_overall(df, "operator_shift_id", dimension="MAN"))
    except InsufficientDataError as exc:
        skipped.append({"feature": "operator_shift_id (overall)", "reason": str(exc)})

    batches_present = [b for b in df["sealant_batch_id"].unique() if b != UNKNOWN]
    for batch in sorted(batches_present):
        try:
            results.append(
                test_categorical_category_vs_rest(df, "sealant_batch_id", batch, dimension="MATERIAL")
            )
        except InsufficientDataError as exc:
            skipped.append({"feature": f"sealant_batch_id={batch}", "reason": str(exc)})

    shifts_present = [s for s in df["operator_shift_id"].unique() if s != UNKNOWN]
    for shift in sorted(shifts_present):
        try:
            results.append(
                test_categorical_category_vs_rest(df, "operator_shift_id", shift, dimension="MAN")
            )
        except InsufficientDataError as exc:
            skipped.append({"feature": f"operator_shift_id={shift}", "reason": str(exc)})

    return results, skipped


def _is_per_category_or_continuous(result: AssociationResult) -> bool:
    """Overall categorical tests ("does sealant_batch_id matter at all")
    are screening evidence, not a specific suspect_attribute — a root
    cause must name one batch, one shift, or one machine parameter.
    """
    return result.test_name != "chi_square_test_of_independence" or "=" in result.feature


def run_triage(df: pd.DataFrame) -> dict:
    """Run the full triage pipeline on an already-loaded DataFrame.

    Returns a dict with keys: report (matches the required schema) and
    audit (full statistical workings). Raises TriageError subclasses on
    any condition that would make the output untrustworthy.
    """
    validate_schema(df)
    cleaned, cleaning_report = clean_dataframe(df)

    all_results, skipped_tests = _run_all_association_tests(cleaned)
    if not all_results:
        raise InsufficientDataError("No feature had enough data to test after cleaning; cannot triage.")

    corrected = apply_multiple_comparison_correction(all_results)

    candidates = [
        (result, adj_p, sig)
        for result, adj_p, sig in corrected
        if sig and _is_per_category_or_continuous(result)
    ]
    candidates.sort(key=lambda triple: effect_size_strength_ratio(triple[0].effect_size, triple[0].effect_size_kind), reverse=True)

    method_gap = {
        "dimension": "METHOD",
        "status": "NO_DATA_SOURCE",
        "reason": (
            "No data stream captures Method-dimension attributes (e.g. dispense "
            "program version, work-instruction revision) in the required schema. "
            "This dimension could not be evaluated, not ruled out."
        ),
    }

    if not candidates:
        raise NoRootCauseIdentifiedError(
            "No feature remained statistically significant after Benjamini-Hochberg "
            "correction; no isolable root cause in the available data."
        )

    primary_result, primary_adj_p, _ = candidates[0]
    primary_category = _suspect_category(primary_result)

    ruled_out = []
    conditional_checks = []
    for other_result, other_adj_p, _ in candidates[1:]:
        if other_result.feature.split("=")[0] == primary_result.feature.split("=")[0]:
            # Same underlying column as the primary suspect (e.g. a second
            # batch) — not a distinct candidate dimension, skip.
            continue
        candidate_col = other_result.feature.split("=")[0]
        candidate_cat = _suspect_category(other_result)
        try:
            check = conditional_independence_test(
                cleaned,
                candidate_feature=candidate_col,
                candidate_category=candidate_cat,
                primary_feature=primary_result.feature.split("=")[0],
                primary_category=primary_category,
            )
        except InsufficientDataError as exc:
            skipped_tests.append({"feature": other_result.feature, "reason": str(exc)})
            continue

        conditional_checks.append(check)
        if not check["remains_significant"]:
            relationship = _classify_relationship(cleaned, other_result, primary_result, primary_category)
            ruled_out.append({
                "feature": other_result.feature,
                "dimension": other_result.dimension,
                "univariate_p_value": other_result.p_value,
                "adjusted_p_value": float(other_adj_p),
                "conditional_p_value": check["p_value"],
                "classification": relationship["classification"],
                "explanation": relationship["explanation"],
            })
        else:
            # Survives conditioning on the primary suspect: an independent
            # secondary signal, not explained away, but the primary suspect
            # still has the larger effect size and was tested first.
            ruled_out.append({
                "feature": other_result.feature,
                "dimension": other_result.dimension,
                "univariate_p_value": other_result.p_value,
                "adjusted_p_value": float(other_adj_p),
                "conditional_p_value": check["p_value"],
                "classification": "INDEPENDENT_SECONDARY_SIGNAL",
                "explanation": (
                    f"{other_result.feature} remains significantly associated with failure even "
                    f"after conditioning on {primary_result.feature}, so it is not fully explained "
                    "by the primary root cause. It is reported as a secondary signal, not the "
                    "primary root cause, because its effect size is smaller."
                ),
            })

    confidence = compute_confidence_score(primary_adj_p, primary_result.effect_size, primary_result.effect_size_kind)

    total_units = len(df)
    failure_rate = float((df["pressure_test_result"] == "FAIL").mean() * 100)

    summary = _build_summary(
        primary_result, primary_adj_p, confidence, failure_rate, total_units, ruled_out, method_gap
    )

    report = {
        "total_units_analyzed": total_units,
        "failure_rate_percentage": round(failure_rate, 2),
        "primary_root_cause": {
            "category": primary_result.dimension,
            "suspect_attribute": primary_category if primary_category is not None else primary_result.feature,
            "confidence_score": confidence,
            "summary": summary,
        },
    }

    audit = {
        "cleaning_report": cleaning_report.to_dict(),
        "skipped_tests": skipped_tests,
        "all_association_tests": [
            {
                "feature": r.feature,
                "dimension": r.dimension,
                "test_name": r.test_name,
                "statistic": r.statistic,
                "p_value": r.p_value,
                "adjusted_p_value": float(adj_p),
                "significant_after_correction": bool(sig),
                "effect_size": r.effect_size,
                "effect_size_kind": r.effect_size_kind,
                "n_used": r.n_used,
                "detail": r.detail,
            }
            for r, adj_p, sig in corrected
        ],
        "conditional_independence_checks": conditional_checks,
        "ruled_out_signals": ruled_out,
        "dimension_data_gaps": [method_gap],
        "multiple_comparison_method": config.FDR_METHOD,
        "alpha": config.ALPHA,
    }

    return {"report": report, "audit": audit}


def _suspect_category(result: AssociationResult) -> str | None:
    if "=" in result.feature:
        return result.feature.split("=", 1)[1]
    return None


def _classify_relationship(
    df: pd.DataFrame, ruled_out_result: AssociationResult, primary_result: AssociationResult, primary_category: str
) -> dict:
    """Produce a plain-language explanation of why a ruled-out signal
    correlated with failure: mediator (a real downstream effect of the
    root cause) vs confound (coincidental co-occurrence), based on whether
    the ruled-out feature is itself a physical property of the same units
    (mediator) or an unrelated operational attribute (confound).
    """
    primary_col = primary_result.feature.split("=")[0]
    ruled_out_col = ruled_out_result.feature.split("=")[0]

    if ruled_out_col in config.CONTINUOUS_FEATURES:
        classification = "MEDIATOR"
        explanation = (
            f"{ruled_out_col} is elevated on units from {primary_category}, but this is a "
            f"downstream physical side effect of the {primary_result.dimension.lower()} root "
            f"cause, not an independent driver — its association with failure disappears once "
            f"{primary_col} is accounted for."
        )
    else:
        ruled_out_category = _suspect_category(ruled_out_result)
        co_occurrence = float("nan")
        if ruled_out_category is not None:
            is_primary = df[primary_col] == primary_category
            if is_primary.sum() > 0:
                co_occurrence = float((df.loc[is_primary, ruled_out_col] == ruled_out_category).mean() * 100)
        classification = "CONFOUND"
        explanation = (
            f"{ruled_out_category or ruled_out_col} appears associated with failure only because "
            f"{co_occurrence:.0f}% of {primary_category} units happened to co-occur with it "
            f"({ruled_out_col}); it has no residual association with failure once {primary_col} "
            "is held constant, so it is a scheduling coincidence, not a cause."
        )
    return {"classification": classification, "explanation": explanation}


def _build_summary(
    primary_result: AssociationResult,
    adjusted_p: float,
    confidence: float,
    failure_rate: float,
    total_units: int,
    ruled_out: list[dict],
    method_gap: dict,
) -> str:
    suspect = _suspect_category(primary_result) or primary_result.feature
    parts = [
        f"Of {total_units} units analyzed, {failure_rate:.1f}% failed final pressure testing. "
        f"The primary root cause is {primary_result.dimension}: {suspect}, identified via "
        f"{primary_result.test_name} (p={primary_result.p_value:.2e}, Benjamini-Hochberg-adjusted "
        f"p={adjusted_p:.2e}, {primary_result.effect_size_kind}={primary_result.effect_size:.2f}), "
        f"yielding a confidence score of {confidence:.2f}."
    ]
    if ruled_out:
        mediator_or_confound = [r for r in ruled_out if r["classification"] in ("MEDIATOR", "CONFOUND")]
        if mediator_or_confound:
            named = "; ".join(f"{r['feature']} ({r['classification'].lower()})" for r in mediator_or_confound)
            parts.append(
                f"Other signals were investigated and ruled out as non-causal after conditioning "
                f"on the primary suspect: {named}."
            )
        independent = [r for r in ruled_out if r["classification"] == "INDEPENDENT_SECONDARY_SIGNAL"]
        if independent:
            named = "; ".join(r["feature"] for r in independent)
            parts.append(f"Independent secondary signals with smaller effect sizes were also found: {named}.")
    parts.append(
        f"The {method_gap['dimension']} dimension could not be evaluated: {method_gap['reason']}"
    )
    return " ".join(parts)


def _json_default(obj):
    """Defense-in-depth for numpy scalar types that slip past explicit
    casts (e.g. a future test result field). Converts, never fabricates —
    if it's not a numpy scalar this still raises TypeError as normal.
    """
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def run_triage_to_files(input_csv: Path, report_path: Path, audit_path: Path) -> dict:
    df = pd.read_csv(input_csv)
    result = run_triage(df)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(result["report"], f, indent=2, default=_json_default)
    with open(audit_path, "w") as f:
        json.dump(result["audit"], f, indent=2, default=_json_default)

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent.parent
    parser.add_argument("--input", type=Path, default=base / "data" / "factory_telemetry.csv")
    parser.add_argument("--report-out", type=Path, default=base / "output" / "root_cause_report.json")
    parser.add_argument("--audit-out", type=Path, default=base / "output" / "statistical_audit.json")
    args = parser.parse_args(argv)

    try:
        result = run_triage_to_files(args.input, args.report_out, args.audit_out)
    except TriageError as exc:
        print(f"TRIAGE FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result["report"], indent=2))
    print(f"\nFull statistical workings: {args.audit_out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
