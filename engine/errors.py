"""Exception types for the triage engine.

Per the "correctness over convenience" requirement, the engine never
falls back silently to a plausible-looking wrong answer. Any condition
that would make a statistical claim untrustworthy raises one of these,
with a specific, actionable message, instead of proceeding.
"""


class TriageError(Exception):
    """Base class for all triage-engine failures."""


class SchemaValidationError(TriageError):
    """Raised when the input dataset does not match the required schema."""


class InsufficientDataError(TriageError):
    """Raised when too little clean data remains to run a given test."""


class NoRootCauseIdentifiedError(TriageError):
    """Raised when no feature clears significance after correction.

    This is a legitimate, reportable outcome (not every spike has an
    isolable cause in the available data) — callers should catch this
    and emit a report that says so, rather than treating it as a crash.
    """
