"""Statistical association, multiple-comparison correction, and conditional
independence testing for the triage engine.

FR2.3: every feature is tested with a method appropriate to its type.
FR2.5: a feature that is merely correlated with the outcome (a mediator or
confound of the true cause) is distinguished from an independent root
cause via conditional/multivariate analysis, not univariate correlation
alone.
FR2.6: confidence scores are computed from a stated, repeatable formula —
never a hardcoded literal.

No `if parameter < X` root-cause logic anywhere in this module: every
decision is the output of a named hypothesis test or a documented
transformation of one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

import config
from engine.cleaning import UNKNOWN
from engine.errors import InsufficientDataError

MIN_GROUP_SIZE = 2  # below this a t-test / chi-square is not meaningful


@dataclass
class AssociationResult:
    feature: str
    dimension: str
    test_name: str
    statistic: float
    p_value: float
    effect_size: float
    effect_size_kind: str  # "cohens_d" or "cramers_v"
    n_used: int
    detail: dict


def _outcome_bool(df: pd.DataFrame) -> pd.Series:
    return df["pressure_test_result"] == "FAIL"


def test_continuous_feature(df: pd.DataFrame, feature: str, dimension: str) -> AssociationResult:
    """Welch's t-test (primary, robust to unequal variance) with Mann-Whitney U
    as a distribution-free cross-check, and Cohen's d as the effect size.
    """
    valid = df[df[feature].notna()]
    fail = valid.loc[_outcome_bool(valid), feature]
    passed = valid.loc[~_outcome_bool(valid), feature]

    if len(fail) < MIN_GROUP_SIZE or len(passed) < MIN_GROUP_SIZE:
        raise InsufficientDataError(
            f"Not enough non-null data to test '{feature}': "
            f"{len(fail)} FAIL rows, {len(passed)} PASS rows (need >= {MIN_GROUP_SIZE} each)."
        )

    t_stat, p_value = stats.ttest_ind(fail, passed, equal_var=False)
    u_stat, u_p_value = stats.mannwhitneyu(fail, passed, alternative="two-sided")

    pooled_sd = np.sqrt(((fail.std(ddof=1) ** 2) + (passed.std(ddof=1) ** 2)) / 2)
    cohens_d = (fail.mean() - passed.mean()) / pooled_sd if pooled_sd > 0 else 0.0

    return AssociationResult(
        feature=feature,
        dimension=dimension,
        test_name="welch_t_test",
        statistic=float(t_stat),
        p_value=float(p_value),
        effect_size=float(cohens_d),
        effect_size_kind="cohens_d",
        n_used=len(fail) + len(passed),
        detail={
            "mean_fail": float(fail.mean()),
            "mean_pass": float(passed.mean()),
            "n_fail": int(len(fail)),
            "n_pass": int(len(passed)),
            "mann_whitney_u": float(u_stat),
            "mann_whitney_p_value": float(u_p_value),
        },
    )


def _cramers_v(contingency: pd.DataFrame, chi2: float) -> float:
    n = contingency.to_numpy().sum()
    r, k = contingency.shape
    return float(np.sqrt((chi2 / n) / (min(r - 1, k - 1) or 1)))


def test_categorical_feature_overall(df: pd.DataFrame, feature: str, dimension: str) -> AssociationResult:
    """Chi-square test of independence across all categories of `feature`
    vs. pressure_test_result, with Cramer's V as the effect size. Rows with
    an unresolved/missing category (UNKNOWN) are excluded from this test.
    """
    valid = df[df[feature] != UNKNOWN]
    contingency = pd.crosstab(valid[feature], valid["pressure_test_result"])

    if contingency.shape[0] < 2 or (contingency.to_numpy() < 1).all():
        raise InsufficientDataError(
            f"Not enough categories/data to test '{feature}' overall association."
        )

    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
    cramers_v = _cramers_v(contingency, chi2)

    return AssociationResult(
        feature=feature,
        dimension=dimension,
        test_name="chi_square_test_of_independence",
        statistic=float(chi2),
        p_value=float(p_value),
        effect_size=cramers_v,
        effect_size_kind="cramers_v",
        n_used=int(contingency.to_numpy().sum()),
        detail={
            "degrees_of_freedom": int(dof),
            "categories": list(contingency.index),
            "min_expected_cell_count": float(expected.min()),
        },
    )


def test_categorical_category_vs_rest(
    df: pd.DataFrame, feature: str, category: str, dimension: str
) -> AssociationResult:
    """One-vs-rest 2x2 test for a single category (e.g. one specific batch)
    against all other categories combined. Uses Fisher's exact test when any
    expected cell count is too small for chi-square to be reliable,
    otherwise chi-square — both report an odds ratio as the effect size
    reference alongside Cramer's V for consistency with the overall test.
    """
    valid = df[df[feature] != UNKNOWN]
    is_category = valid[feature] == category
    contingency = pd.crosstab(is_category, valid["pressure_test_result"])
    contingency = contingency.reindex(index=[True, False], fill_value=0)

    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        raise InsufficientDataError(
            f"Not enough data to test category '{category}' of '{feature}'."
        )

    _, _, _, expected = stats.chi2_contingency(contingency)
    use_fisher = expected.min() < config.MIN_EXPECTED_CELL_COUNT_FOR_CHI2

    if use_fisher:
        odds_ratio, p_value = stats.fisher_exact(contingency)
        chi2 = float("nan")
        test_name = "fisher_exact_test"
    else:
        chi2, p_value, _, _ = stats.chi2_contingency(contingency)
        table = contingency.to_numpy()
        # Haldane-Anscombe correction avoids divide-by-zero on sparse cells.
        a, b = table[0, 0] + 0.5, table[0, 1] + 0.5
        c, d = table[1, 0] + 0.5, table[1, 1] + 0.5
        odds_ratio = (a * d) / (b * c)
        test_name = "chi_square_test_of_independence"

    cramers_v = _cramers_v(contingency, chi2) if not use_fisher else _fisher_effect_size(contingency)

    return AssociationResult(
        feature=f"{feature}={category}",
        dimension=dimension,
        test_name=test_name,
        statistic=float(chi2) if not use_fisher else float("nan"),
        p_value=float(p_value),
        effect_size=cramers_v,
        effect_size_kind="cramers_v",
        n_used=int(contingency.to_numpy().sum()),
        detail={
            "category": category,
            "odds_ratio": float(odds_ratio),
            "used_fisher_exact": bool(use_fisher),
            "fail_rate_in_category": float(
                valid.loc[is_category, "pressure_test_result"].eq("FAIL").mean()
            ),
            "fail_rate_rest": float(
                valid.loc[~is_category, "pressure_test_result"].eq("FAIL").mean()
            ),
        },
    )


def _fisher_effect_size(contingency: pd.DataFrame) -> float:
    """Cramer's V computed from the same table Fisher's exact test used,
    so every categorical result carries a comparable effect-size figure
    regardless of which test computed its p-value.
    """
    chi2, _, _, _ = stats.chi2_contingency(contingency)
    return _cramers_v(contingency, chi2)


def apply_multiple_comparison_correction(
    results: list[AssociationResult],
) -> list[tuple[AssociationResult, float, bool]]:
    """Benjamini-Hochberg FDR correction across the full family of tests run.

    Returns (result, adjusted_p_value, is_significant) triples.
    """
    if not results:
        return []
    p_values = [r.p_value for r in results]
    reject, adjusted, _, _ = multipletests(p_values, alpha=config.ALPHA, method=config.FDR_METHOD)
    return list(zip(results, adjusted, reject))


def conditional_independence_test(
    df: pd.DataFrame,
    candidate_feature: str,
    candidate_category: str | None,
    primary_feature: str,
    primary_category: str,
) -> dict:
    """Test whether `candidate_feature` carries independent explanatory power
    for the outcome once the primary suspect is already accounted for.

    Fits two nested logistic regressions:
      reduced: pressure_test_result ~ is_primary_suspect
      full:    pressure_test_result ~ is_primary_suspect + candidate_term
    and runs a likelihood-ratio test on the deviance difference (chi-square,
    df = number of parameters candidate_term adds). If adding the candidate
    does not significantly improve the model beyond the primary suspect
    alone, the candidate's univariate association was fully explained by
    co-occurring with the primary suspect — i.e. it is a confound or
    mediator, not an independent cause. This is the FR2.5 multivariate
    check: it is what separates a true root cause from a correlated symptom.

    `candidate_category` is the specific category to indicator-code if
    candidate_feature is categorical; pass None if candidate_feature is
    continuous (its raw, standardized value is used).
    """
    is_categorical_candidate = candidate_category is not None
    cols_needed = [primary_feature, "pressure_test_result", candidate_feature]
    valid = df.dropna(subset=[candidate_feature, primary_feature, "pressure_test_result"])
    valid = valid[valid[primary_feature] != UNKNOWN]
    if is_categorical_candidate:
        valid = valid[valid[candidate_feature] != UNKNOWN]

    if len(valid) < 20:
        raise InsufficientDataError(
            f"Not enough complete rows ({len(valid)}) to run a conditional test of "
            f"'{candidate_feature}' controlling for '{primary_feature}'."
        )

    y = (valid["pressure_test_result"] == "FAIL").astype(int)
    is_primary = (valid[primary_feature] == primary_category).astype(int)

    if is_categorical_candidate:
        candidate_term = (valid[candidate_feature] == candidate_category).astype(int)
    else:
        std = valid[candidate_feature].std(ddof=0)
        candidate_term = (valid[candidate_feature] - valid[candidate_feature].mean()) / (std or 1.0)

    X_reduced = sm.add_constant(pd.DataFrame({"is_primary_suspect": is_primary}))
    X_full = sm.add_constant(pd.DataFrame({
        "is_primary_suspect": is_primary,
        "candidate_term": candidate_term,
    }))

    reduced_model, reduced_regularized = _fit_logit_robust(y, X_reduced)
    full_model, full_regularized = _fit_logit_robust(y, X_full)

    lr_statistic = max(0.0, 2 * (full_model.llf - reduced_model.llf))
    df_diff = X_full.shape[1] - X_reduced.shape[1]
    p_value = float(stats.chi2.sf(lr_statistic, df_diff))

    return {
        "candidate_feature": candidate_feature,
        "candidate_category": candidate_category,
        "conditioned_on": f"{primary_feature}={primary_category}",
        "test_name": "likelihood_ratio_test_nested_logit",
        "statistic": float(lr_statistic),
        "degrees_of_freedom": int(df_diff),
        "p_value": p_value,
        "candidate_coefficient": float(full_model.params.get("candidate_term", float("nan"))),
        "n_used": int(len(valid)),
        "remains_significant": bool(p_value < config.ALPHA),
        "used_regularized_fit": bool(reduced_regularized or full_regularized),
    }


def _fit_logit_robust(y: pd.Series, X: pd.DataFrame):
    """Fit a logistic regression, falling back to L2-regularized (ridge)
    fitting if the unpenalized MLE hits (quasi-)perfect separation — a
    known failure mode of plain logistic regression on sparse categorical
    interactions, not a bug in the data. Returns (fitted_model, used_ridge).
    Ridge fitting still yields a valid llf for the likelihood-ratio
    comparison; the fallback is recorded in the result, never silent.
    """
    try:
        model = sm.Logit(y, X).fit(disp=0, method="newton", maxiter=100)
        if np.all(np.isfinite(model.params)):
            return model, False
    except Exception:
        pass
    model = sm.Logit(y, X).fit_regularized(disp=0, alpha=1.0, L1_wt=0.0, maxiter=500)
    return model, True


def _effect_size_reference(kind: str) -> float:
    return {
        "cohens_d": config.COHENS_D_LARGE_EFFECT_REFERENCE,
        "cramers_v": config.CRAMERS_V_LARGE_EFFECT_REFERENCE,
    }[kind]


def effect_size_strength_ratio(effect_size: float, kind: str) -> float:
    """Uncapped ratio of an effect size to Cohen's (1988) 'large effect'
    reference for that statistic. Used to RANK candidates against each
    other across different test types (Cohen's d vs. Cramer's V aren't on
    the same numeric scale, but both are meaningfully comparable once
    expressed as multiples of their own 'large effect' convention).

    Deliberately uncapped, unlike normalize_effect_size(): two candidates
    that both clip to 1.0 under a [0, 1] cap would tie and fall back to
    arbitrary list order, which can silently rank a strong mediator above
    an even-stronger true cause. Ranking must see the full magnitude.
    """
    return float(abs(effect_size) / _effect_size_reference(kind))


def normalize_effect_size(effect_size: float, kind: str) -> float:
    """Map an effect size onto [0, 1] against Cohen's (1988) 'large effect'
    convention for that statistic. This is a fixed, published reference
    point (not a value chosen to make any single finding look good), used
    only to scale the confidence score — capped because a confidence score
    is bounded, unlike a ranking key (see effect_size_strength_ratio).
    """
    return float(min(1.0, effect_size_strength_ratio(effect_size, kind)))


def compute_confidence_score(adjusted_p_value: float, effect_size: float, effect_size_kind: str) -> float:
    """confidence = (1 - BH-adjusted p-value) * normalized effect size,
    capped at 0.99 (a statistical test never yields absolute certainty).

    Both terms are necessary: a tiny p-value from a huge sample with a
    trivial effect size should not read as "high confidence root cause",
    and a large effect size measured with too little evidence to clear
    significance should not either.
    """
    strength = normalize_effect_size(effect_size, effect_size_kind)
    score = (1.0 - adjusted_p_value) * strength
    return float(round(min(score, 0.99), 2))
