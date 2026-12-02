"""A/B testing framework: stratified assignment, power analysis, SRM check and analysis.

Historical users are partitioned into two analysis arms and each arm's recommendation
lists are scored against logged ratings. No recommendations were delivered to users.
This exercises experiment-analysis code; it is neither a live A/B test nor an unbiased
counterfactual replay, because exposure propensities are unavailable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import NormalIndPower, TTestIndPower
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_effectsize

from .config import SEED


def stratified_assignment(strata: pd.Series, seed: int = SEED, treat_share: float = 0.5) -> pd.Series:
    """Randomly assign units within each stratum (exact 50/50 per stratum up to rounding)."""
    rng = np.random.default_rng(seed)
    groups = pd.Series(index=strata.index, dtype=object)
    for _, idx in strata.groupby(strata).groups.items():
        idx = np.array(idx)
        rng.shuffle(idx)
        n_t = int(round(len(idx) * treat_share))
        groups.loc[idx[:n_t]] = "treatment"
        groups.loc[idx[n_t:]] = "control"
    return groups


def srm_check(n_control: int, n_treatment: int, expected_share: float = 0.5) -> dict:
    """Sample-ratio-mismatch chi-square goodness-of-fit test."""
    n = n_control + n_treatment
    chi2, p = stats.chisquare([n_control, n_treatment], [n * (1 - expected_share), n * expected_share])
    return {"n_control": n_control, "n_treatment": n_treatment, "chi2": float(chi2), "p": float(p)}


def required_n_proportion(p_base: float, rel_lift: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users per arm to detect a relative lift on a proportion (two-sided)."""
    es = proportion_effectsize(p_base * (1 + rel_lift), p_base)
    return int(np.ceil(NormalIndPower().solve_power(effect_size=abs(es), alpha=alpha, power=power, ratio=1.0)))


def mde_proportion(p_base: float, n_per_arm: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable *absolute* difference for a proportion with n users per arm."""
    h = NormalIndPower().solve_power(nobs1=n_per_arm, alpha=alpha, power=power, ratio=1.0)
    # invert Cohen's h: h = 2 asin(sqrt(p1)) - 2 asin(sqrt(p0))
    p1 = np.sin(np.arcsin(np.sqrt(p_base)) + h / 2) ** 2
    return float(p1 - p_base)


def required_n_continuous(effect_size_d: float, alpha: float = 0.05, power: float = 0.8) -> int:
    return int(np.ceil(TTestIndPower().solve_power(effect_size=abs(effect_size_d), alpha=alpha, power=power)))


def achieved_power_proportion(p0: float, p1: float, n_per_arm: int, alpha: float = 0.05) -> float:
    es = abs(proportion_effectsize(p1, p0))
    return float(NormalIndPower().power(effect_size=es, nobs1=n_per_arm, alpha=alpha, ratio=1.0))


def proportion_test(x_c: int, n_c: int, x_t: int, n_t: int) -> dict:
    if n_c <= 0 or n_t <= 0 or not (0 <= x_c <= n_c and 0 <= x_t <= n_t):
        raise ValueError("Each arm needs a positive sample size and a valid event count.")
    table = np.array([[x_t, n_t - x_t], [x_c, n_c - x_c]])
    pc, pt = x_c / n_c, x_t / n_t
    lo, hi = confint_proportions_2indep(x_t, n_t, x_c, n_c, method="newcomb")
    if (table.sum(axis=0) == 0).any():  # no events (or no non-events) in either arm
        return {"rate_control": pc, "rate_treatment": pt, "abs_diff": pt - pc, "diff_ci_low": float(lo),
                "diff_ci_high": float(hi), "rel_lift": 0.0 if pc > 0 else np.nan,
                "chi2": 0.0, "p_chi2": 1.0, "p_chi2_yates": 1.0,
                "p_fisher": 1.0, "min_expected_count": 0.0}
    chi2, p, _, expected = stats.chi2_contingency(table, correction=False)
    chi2_y, p_y, _, _ = stats.chi2_contingency(table, correction=True)
    # Fisher's exact test is reported alongside; it is the valid choice when expected counts < 5
    p_f = float(stats.fisher_exact(table).pvalue)
    return {
        "rate_control": pc,
        "rate_treatment": pt,
        "abs_diff": pt - pc,
        "diff_ci_low": float(lo),
        "diff_ci_high": float(hi),
        "rel_lift": (pt - pc) / pc if pc > 0 else np.nan,
        "chi2": float(chi2),
        "p_chi2": float(p),
        "p_chi2_yates": float(p_y),
        "p_fisher": p_f,
        "min_expected_count": float(expected.min()),
    }


def continuous_test(control: np.ndarray, treatment: np.ndarray) -> dict:
    c, t = np.asarray(control, float), np.asarray(treatment, float)
    w = stats.ttest_ind(t, c, equal_var=False)
    mw = stats.mannwhitneyu(t, c, alternative="two-sided")
    se = np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c))
    dfree = float(w.df)
    q = stats.t.ppf(0.975, dfree)
    pooled = np.sqrt((t.var(ddof=1) + c.var(ddof=1)) / 2)
    return {
        "mean_control": c.mean(),
        "mean_treatment": t.mean(),
        "abs_diff": t.mean() - c.mean(),
        "diff_ci_low": t.mean() - c.mean() - q * se,
        "diff_ci_high": t.mean() - c.mean() + q * se,
        "rel_lift": (t.mean() - c.mean()) / c.mean() if c.mean() != 0 else np.nan,
        "cohens_d": (t.mean() - c.mean()) / pooled if pooled > 0 else 0.0,
        "welch_t": float(w.statistic),
        "p_welch": float(w.pvalue),
        "p_mannwhitney": float(mw.pvalue),
    }
