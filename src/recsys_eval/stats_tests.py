"""Statistical hypothesis testing for offline model comparison.

Per-user metric vectors are *paired* across models (same users, same ground truth), so
paired t-tests, Wilcoxon signed-rank tests, the Friedman test and repeated-measures ANOVA
are appropriate.  Family-wise error is controlled with Holm; FDR with Benjamini-Hochberg.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .config import SEED


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = SEED) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Bootstrap observations must be nonempty and finite.")
    means = np.empty(n_boot)
    # Bound memory usage for the full interaction table.
    for start in range(0, n_boot, 100):
        stop = min(start + 100, n_boot)
        idx = rng.integers(0, len(x), size=(stop - start, len(x)))
        means[start:stop] = x[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def cluster_ratio_ci(values: np.ndarray, users: np.ndarray, n_boot: int = 2000,
                     alpha: float = 0.05, seed: int = SEED) -> tuple[float, float]:
    """CI for the interaction-weighted mean, resampling whole users with replacement."""
    frame = pd.DataFrame({"value": values, "user": users})
    groups = frame.groupby("user")["value"].agg(["sum", "count"])
    sums, counts = groups["sum"].to_numpy(), groups["count"].to_numpy()
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for start in range(0, n_boot, 100):
        stop = min(start + 100, n_boot)
        idx = rng.integers(0, len(groups), size=(stop - start, len(groups)))
        means[start:stop] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def summarise(wide: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    rows = []
    for m in wide.columns:
        lo, hi = bootstrap_ci(wide[m].to_numpy(), n_boot)
        rows.append({"model": m, "mean": wide[m].mean(), "ci_low": lo, "ci_high": hi, "n": len(wide)})
    return pd.DataFrame(rows)


def paired_comparisons(wide: pd.DataFrame, reference: str, n_boot: int = 2000, alpha: float = 0.05) -> pd.DataFrame:
    """Compare every model with ``reference`` on paired per-user values."""
    rows = []
    ref = wide[reference].to_numpy(float)
    for m in wide.columns:
        if m == reference:
            continue
        x = wide[m].to_numpy(float)
        d = x - ref
        t = stats.ttest_rel(x, ref)
        try:
            w_p = float(stats.wilcoxon(x, ref, zero_method="wilcox").pvalue) if np.any(d != 0) else 1.0
        except ValueError:  # all differences zero
            w_p = 1.0
        lo, hi = bootstrap_ci(d, n_boot, alpha)
        sd = d.std(ddof=1)
        rows.append(
            {
                "model": m,
                "reference": reference,
                "mean_model": x.mean(),
                "mean_reference": ref.mean(),
                "mean_diff": d.mean(),
                "diff_ci_low": lo,
                "diff_ci_high": hi,
                "cohens_dz": d.mean() / sd if sd > 0 else 0.0,
                "t_stat": float(t.statistic),
                "t_p": float(t.pvalue) if np.any(d != 0) else 1.0,
                "wilcoxon_p": w_p,
            }
        )
    out = pd.DataFrame(rows)
    for col in ("t_p", "wilcoxon_p"):
        out[f"{col}_holm"] = multipletests(out[col], alpha=alpha, method="holm")[1]
        out[f"{col}_bh"] = multipletests(out[col], alpha=alpha, method="fdr_bh")[1]
    out["significant_holm"] = (out["t_p_holm"] < alpha) & (out["wilcoxon_p_holm"] < alpha)
    return out


def all_pairs(wide: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """All pairwise Wilcoxon tests with Holm correction (post-hoc after Friedman)."""
    cols = list(wide.columns)
    rows = []
    for a in range(len(cols)):
        for b in range(a + 1, len(cols)):
            x, y = wide[cols[a]].to_numpy(float), wide[cols[b]].to_numpy(float)
            try:
                p = float(stats.wilcoxon(x, y, zero_method="wilcox").pvalue) if np.any(x != y) else 1.0
            except ValueError:
                p = 1.0
            rows.append({"model_a": cols[a], "model_b": cols[b], "mean_diff": (x - y).mean(), "wilcoxon_p": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = multipletests(out["wilcoxon_p"], method="holm")[1]
    out["significant"] = out["p_holm"] < alpha
    return out


def rm_anova(wide: pd.DataFrame) -> dict:
    """One-way repeated-measures ANOVA (closed form) with Greenhouse-Geisser correction.

    Computed from sums of squares directly; a design-matrix implementation (statsmodels AnovaRM)
    needs O((n*k)^2) memory, which is infeasible for thousands of users.
    """
    y = wide.to_numpy(float)
    n, k = y.shape
    grand = y.mean()
    ss_model = n * ((y.mean(axis=0) - grand) ** 2).sum()
    ss_subj = k * ((y.mean(axis=1) - grand) ** 2).sum()
    ss_total = ((y - grand) ** 2).sum()
    ss_err = ss_total - ss_model - ss_subj
    df1, df2 = k - 1, (k - 1) * (n - 1)
    f = (ss_model / df1) / (ss_err / df2)
    p = float(stats.f.sf(f, df1, df2))
    # Greenhouse-Geisser epsilon from the double-centred covariance matrix of the conditions
    s = np.cov(y, rowvar=False)
    c = np.eye(k) - np.ones((k, k)) / k
    sc = c @ s @ c
    eps = float(np.trace(sc) ** 2 / ((k - 1) * (sc**2).sum()))
    eps = min(max(eps, 1.0 / (k - 1)), 1.0)
    p_gg = float(stats.f.sf(f, df1 * eps, df2 * eps))
    return {"F": float(f), "df1": df1, "df2": df2, "p": p, "gg_epsilon": eps, "p_gg": p_gg,
            "partial_eta_sq": float(ss_model / (ss_model + ss_err))}


def omnibus(wide: pd.DataFrame) -> dict:
    """Friedman test and one-way repeated-measures ANOVA across all models."""
    fr = stats.friedmanchisquare(*[wide[c].to_numpy(float) for c in wide.columns])
    an = rm_anova(wide)
    f, df1, df2, p, eta = an["F"], an["df1"], an["df2"], an["p"], an["partial_eta_sq"]
    return {
        "friedman_chi2": float(fr.statistic),
        "friedman_p": float(fr.pvalue),
        "rm_anova_F": f,
        "rm_anova_df1": df1,
        "rm_anova_df2": df2,
        "rm_anova_p": p,
        "partial_eta_sq": eta,
        "rm_anova_gg_epsilon": an["gg_epsilon"],
        "rm_anova_p_greenhouse_geisser": an["p_gg"],
        "n_subjects": int(len(wide)),
        "k_models": int(wide.shape[1]),
    }
