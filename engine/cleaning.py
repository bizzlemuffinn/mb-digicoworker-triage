"""Cleaning and normalization for manually-entered categorical fields.

FR2.2 / Section 7 legacy-systems constraint: shift logs are hand-keyed by
supervisors and carry entry errors. This module canonicalizes known typo
patterns (case, whitespace, dropped prefixes) so a data-entry variant is
never treated as a distinct, unrelated category. Anything it can't
confidently resolve is labeled UNKNOWN and excluded from category-specific
statistical tests — never silently dropped, never silently guessed.

Missing-value policy (documented, non-silent):
  * Continuous features: rows with a null value are excluded listwise from
    that specific feature's test only (not from the whole dataset).
  * Categorical features: null values (MES batch-lag) and unresolvable
    entries (typos with no confident canonical match) are both mapped to
    the sentinel "UNKNOWN" and excluded from that field's association
    tests. Every exclusion is counted and surfaced in the cleaning report
    for the audit artifact.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field

import pandas as pd

import config

UNKNOWN = "UNKNOWN"
_FUZZY_MATCH_CUTOFF = 0.6


@dataclass
class CleaningReport:
    corrected_counts: dict[str, int] = field(default_factory=dict)
    unresolved_counts: dict[str, int] = field(default_factory=dict)
    missing_counts: dict[str, int] = field(default_factory=dict)
    correction_examples: dict[str, list[tuple[str, str]]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "corrected_counts": self.corrected_counts,
            "unresolved_counts": self.unresolved_counts,
            "missing_counts": self.missing_counts,
            "correction_examples": {
                k: [f"{raw!r} -> {canon!r}" for raw, canon in v]
                for k, v in self.correction_examples.items()
            },
        }


def _canonicalize_value(raw: str, canonical_values: list[str]) -> str | None:
    """Return the canonical value for a raw entry, or None if unresolvable."""
    normalized = raw.strip().upper().replace(" ", "_")
    if normalized in canonical_values:
        return normalized

    # Handle "SHIFT_A" (dropped OP_ prefix) and similar structural variants
    # before falling back to fuzzy matching.
    for canon in canonical_values:
        if normalized == canon.replace("OP_", ""):
            return canon

    matches = difflib.get_close_matches(
        normalized, canonical_values, n=1, cutoff=_FUZZY_MATCH_CUTOFF
    )
    return matches[0] if matches else None


def _clean_categorical_column(
    series: pd.Series, canonical_values: list[str], report: CleaningReport, column_name: str
) -> pd.Series:
    missing_mask = series.isna()
    report.missing_counts[column_name] = int(missing_mask.sum())

    cleaned = series.copy()
    corrected = 0
    unresolved = 0
    examples: list[tuple[str, str]] = []

    for idx in series.index[~missing_mask]:
        raw = series.at[idx]
        if raw in canonical_values:
            continue
        resolved = _canonicalize_value(str(raw), canonical_values)
        if resolved is not None:
            cleaned.at[idx] = resolved
            corrected += 1
            if len(examples) < 5:
                examples.append((raw, resolved))
        else:
            cleaned.at[idx] = UNKNOWN
            unresolved += 1

    cleaned = cleaned.fillna(UNKNOWN)

    report.corrected_counts[column_name] = corrected
    report.unresolved_counts[column_name] = unresolved
    if examples:
        report.correction_examples[column_name] = examples
    return cleaned


def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Return a cleaned copy of df plus a report of every correction/exclusion made."""
    report = CleaningReport()
    cleaned = df.copy()

    cleaned["operator_shift_id"] = _clean_categorical_column(
        cleaned["operator_shift_id"], config.SHIFTS, report, "operator_shift_id"
    )
    cleaned["sealant_batch_id"] = _clean_categorical_column(
        cleaned["sealant_batch_id"], list(config.BATCH_PROPORTIONS), report, "sealant_batch_id"
    )

    for feature in config.CONTINUOUS_FEATURES:
        n_missing = int(cleaned[feature].isna().sum())
        report.missing_counts[feature] = n_missing

    return cleaned, report
