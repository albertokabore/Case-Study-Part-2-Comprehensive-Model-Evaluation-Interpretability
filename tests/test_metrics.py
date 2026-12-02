"""Unit tests for metric, statistics and A/B-testing helpers (hand-computed expectations)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recsys_eval import abtest, metrics, stats_tests  # noqa: E402
from recsys_eval.config import Config  # noqa: E402
from recsys_eval.data import clean, kcore  # noqa: E402


def test_rmse_mae():
    y, p = np.array([1, 3, 5]), np.array([2, 3, 3])
    assert metrics.rmse(y, p) == pytest.approx(np.sqrt((1 + 0 + 4) / 3))
    assert metrics.mae(y, p) == pytest.approx(1.0)


def test_ranking_metrics_hand_computed():
    recs = {0: np.array([5, 1, 7, 2])}
    truth = {0: {1, 2, 9}}
    out = metrics.per_user_ranking(recs, truth, k=4).iloc[0]
    assert out["precision"] == pytest.approx(2 / 4)
    assert out["recall"] == pytest.approx(2 / 3)
    assert out["hit"] == 1.0
    dcg = 1 / np.log2(3) + 1 / np.log2(5)
    idcg = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert out["ndcg"] == pytest.approx(dcg / idcg)
    # AP@4: hits at ranks 2 and 4 -> (1/2 + 2/4) / min(3,4)
    assert out["map"] == pytest.approx((0.5 + 0.5) / 3)


def test_perfect_and_empty_ranking():
    perfect = metrics.per_user_ranking({0: np.array([1, 2])}, {0: {1, 2}}, k=2).iloc[0]
    assert perfect["ndcg"] == pytest.approx(1.0) and perfect["map"] == pytest.approx(1.0)
    empty = metrics.per_user_ranking({}, {0: {1}}, k=2).iloc[0]
    assert empty["hit"] == 0 and empty["ndcg"] == 0


def test_gini_and_coverage():
    even = {0: np.array([0, 1]), 1: np.array([2, 3])}
    assert metrics.gini_exposure(even, 4, 2) == pytest.approx(0.0)
    assert metrics.catalog_coverage(even, 8, 2) == pytest.approx(0.5)
    skew = {0: np.array([0]), 1: np.array([0]), 2: np.array([0])}
    assert metrics.gini_exposure(skew, 4, 1) == pytest.approx(0.75)


def test_topk_from_scores_ordering():
    s = np.array([[0.1, 0.9, 0.5, -np.inf]])
    assert metrics.topk_from_scores(s, 2).tolist() == [[1, 2]]


def test_item_cosine_diagonal_is_one():
    m = sp.csr_matrix(np.array([[1, 1, 0], [1, 0, 1]], dtype=float))
    s = metrics.item_cosine(m).block([0, 1, 2], [0, 1, 2])
    assert np.allclose(np.diag(s), 1.0)
    assert s[0, 1] == pytest.approx(1 / np.sqrt(2))


def test_paired_comparisons_detects_shift():
    rng = np.random.default_rng(0)
    base = rng.normal(size=300)
    wide = pd.DataFrame({"a": base, "b": base + 0.5 + rng.normal(scale=0.1, size=300), "c": base})
    res = stats_tests.paired_comparisons(wide, reference="a", n_boot=200).set_index("model")
    assert res.loc["b", "significant_holm"]
    assert res.loc["b", "diff_ci_low"] > 0.4


def test_stratified_assignment_balanced():
    strata = pd.Series(["x"] * 100 + ["y"] * 51)
    g = abtest.stratified_assignment(strata, seed=1)
    assert (g[strata == "x"] == "treatment").sum() == 50
    assert abs((g[strata == "y"] == "treatment").sum() - 25.5) <= 0.5


def test_power_roundtrip():
    n = abtest.required_n_proportion(0.10, 0.20)
    mde = abtest.mde_proportion(0.10, n)
    assert mde == pytest.approx(0.02, rel=0.02)


def test_proportion_test_identical_groups():
    r = abtest.proportion_test(50, 500, 50, 500)
    assert r["abs_diff"] == 0 and r["p_chi2"] == pytest.approx(1.0)


def test_clean_removes_duplicates_and_bots():
    day = 86_400
    rows = [("u1", "i1", 5.0, day), ("u1", "i1", 4.0, 2 * day)]  # keep first observation
    rows += [("bot", f"x{k}", 5.0, 3 * day) for k in range(25)]  # 25 ratings in one day
    df = pd.DataFrame(rows, columns=["user", "item", "rating", "ts"])
    out, audit = clean(df, Config(), bot_fit_end=4 * day)
    assert audit["duplicate_user_item"] == 1
    assert "bot" not in set(out["user"])
    assert out.loc[out["user"] == "u1", "rating"].item() == 5.0


def test_future_burst_does_not_erase_training_user():
    day = 86_400
    rows = [("future_burst", "first", 4.0, day)]
    rows += [("ordinary", f"p{k}", float(k % 5 + 1), (k + 2) * day) for k in range(10)]
    rows += [("future_burst", f"x{k}", 5.0, 100 * day) for k in range(25)]
    out, audit = clean(pd.DataFrame(rows, columns=["user", "item", "rating", "ts"]),
                       Config(), bot_fit_end=50 * day)
    assert audit["bot_users_total"] == 0
    assert ((out.user == "future_burst") & (out.ts == day)).any()


@pytest.mark.parametrize("events", [0, 10])
def test_degenerate_proportion_intervals_retain_uncertainty(events):
    result = abtest.proportion_test(events, 10, events, 10)
    assert result["p_fisher"] == 1
    assert result["diff_ci_low"] < 0 < result["diff_ci_high"]


def test_identical_paired_models_have_valid_adjusted_pvalues():
    wide = pd.DataFrame({"a": [0, 1, 2], "same": [0, 1, 2], "other": [0.1, 1, 2.2]})
    result = stats_tests.paired_comparisons(wide, "a", n_boot=100).set_index("model")
    assert result.loc["same", "t_p_holm"] == 1
    assert result["t_p_holm"].notna().all()
    assert result["wilcoxon_p_holm"].notna().all()


def test_cluster_bootstrap_preserves_repeated_user_dependence():
    values = np.repeat([0.0, 10.0], 100)
    users = np.repeat([0, 1], 100)
    low, high = stats_tests.cluster_ratio_ci(values, users, n_boot=1000)
    assert low == 0 and high == 10


def test_rm_anova_matches_reference_implementation():
    from statsmodels.stats.anova import AnovaRM
    rng = np.random.default_rng(4)
    wide = pd.DataFrame(rng.normal(size=(12, 4)) + np.arange(4) / 4)
    long = wide.rename_axis("subject").reset_index().melt(id_vars="subject", var_name="condition")
    reference = AnovaRM(long, "value", "subject", within=["condition"]).fit().anova_table.iloc[0]
    actual = stats_tests.rm_anova(wide)
    assert actual["F"] == pytest.approx(reference["F Value"])
    assert actual["p"] == pytest.approx(reference["Pr > F"])
    assert 1 / 3 <= actual["gg_epsilon"] <= 1


def test_model_cache_invalidates_when_ratings_change(tmp_path, monkeypatch):
    from recsys_eval import pipeline, models

    class CheapModel:
        fits = 0
        def __init__(self, *args, **kwargs):
            pass
        def fit(self, frame):
            CheapModel.fits += 1
            return self

    # Use a serialisable built-in object to keep the fixture independent of torch fitting.
    def fit_and_return_dict(self, frame):
        CheapModel.fits += 1
        return {"ratings": frame.rating.tolist()}
    monkeypatch.setattr(CheapModel, "fit", fit_and_return_dict)
    for name in ("Popularity", "BiasBaseline", "ItemKNN", "ExplicitMF", "AttentiveNeuralRec"):
        monkeypatch.setattr(models, name, CheapModel)
    frame = pd.DataFrame({"u": [0, 0], "i": [0, 1], "rating": [2., 4.], "ts": [1, 2]})
    cache = tmp_path / "models.pkl"
    pipeline.fit_base_models(frame, 1, 2, cache=cache, verbose=False)
    pipeline.fit_base_models(frame, 1, 2, cache=cache, verbose=False)
    assert CheapModel.fits == 5
    frame["rating"] = [3., 3.]
    pipeline.fit_base_models(frame, 1, 2, cache=cache, verbose=False)
    assert CheapModel.fits == 10


def test_kcore_property():
    df = pd.DataFrame({"user": list("aaabbbc"), "item": list("xyzxyzx"), "rating": 5, "ts": 1})
    out = kcore(df, 2, 2)
    assert out["user"].value_counts().min() >= 2 and out["item"].value_counts().min() >= 2
