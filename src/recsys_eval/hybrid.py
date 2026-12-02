"""Feature engineering, candidate generation, content-proxy model and hybrid ranker.

The dataset has no product text/categories/prices, so the "content-based" model uses
*item attribute profiles that can be derived from the data* (popularity, recency, rating
distribution, age) together with user profile attributes.  It never sees user or item IDs.
This is documented as a content-proxy model in the report.

Leakage control: the feature tables are always computed from interactions strictly before a
cutoff; the learned models (content proxy and hybrid ranker) are trained on labels from the
*next* window (validation) and evaluated on the window after that (test).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .config import SEED
from .metrics import topk_from_scores

DAY = 86_400

USER_FEATURES = [
    "user_n_ratings", "user_mean_rating", "user_rating_std", "user_days_since_last",
    "user_tenure_days", "user_hist_logpop_mean",
]
ITEM_FEATURES = [
    "item_log_pop", "item_pop_30d", "item_trend_share", "item_mean_rating_shrunk",
    "item_rating_std", "item_pos_share", "item_age_days", "item_days_since_last",
]
CF_FEATURES = ["knn_score", "knn_rank", "mf_pred", "deep_score", "deep_rank", "pop_rank", "n_sources"]
PAIR_FEATURES = ["pop_gap"]
CONTENT_FEATURES = USER_FEATURES + ITEM_FEATURES + PAIR_FEATURES
HYBRID_FEATURES = CF_FEATURES + USER_FEATURES + ITEM_FEATURES + PAIR_FEATURES

FEATURE_GROUPS = {
    "collaborative (kNN)": ["knn_score", "knn_rank"],
    "latent factor (MF)": ["mf_pred"],
    "deep (attention)": ["deep_score", "deep_rank"],
    "popularity / trend": ["pop_rank", "item_log_pop", "item_pop_30d", "item_trend_share", "pop_gap"],
    "item quality": ["item_mean_rating_shrunk", "item_rating_std", "item_pos_share"],
    "item age / recency": ["item_age_days", "item_days_since_last"],
    "user profile": USER_FEATURES,
    "source agreement": ["n_sources"],
}


# --------------------------------------------------------------------------- profiles
def user_item_profiles(df: pd.DataFrame, n_users: int, n_items: int, cutoff: int):
    """User and item attribute tables computed only from interactions in ``df`` (< cutoff)."""
    gi = df.groupby("i")
    item = pd.DataFrame(index=np.arange(n_items))
    cnt = gi.size().reindex(item.index, fill_value=0)
    item["item_log_pop"] = np.log1p(cnt)
    recent = df[df["ts"] >= cutoff - 30 * DAY].groupby("i").size().reindex(item.index, fill_value=0)
    item["item_pop_30d"] = recent.astype(float)
    item["item_trend_share"] = (recent / cnt.clip(lower=1)).astype(float)
    mu, m = df["rating"].mean(), 10.0
    s = gi["rating"].sum().reindex(item.index, fill_value=0)
    item["item_mean_rating_shrunk"] = (s + m * mu) / (cnt + m)
    item["item_rating_std"] = gi["rating"].std().reindex(item.index).fillna(0.0)
    item["item_pos_share"] = gi["rating"].apply(lambda r: (r >= 4).mean()).reindex(item.index).fillna(0.0)
    item["item_age_days"] = ((cutoff - gi["ts"].min()) / DAY).reindex(item.index).fillna(0.0)
    item["item_days_since_last"] = ((cutoff - gi["ts"].max()) / DAY).reindex(item.index).fillna(9999.0)

    gu = df.groupby("u")
    user = pd.DataFrame(index=np.arange(n_users))
    user["user_n_ratings"] = gu.size().reindex(user.index, fill_value=0).astype(float)
    user["user_mean_rating"] = gu["rating"].mean().reindex(user.index).fillna(mu)
    user["user_rating_std"] = gu["rating"].std().reindex(user.index).fillna(0.0)
    user["user_days_since_last"] = ((cutoff - gu["ts"].max()) / DAY).reindex(user.index).fillna(9999.0)
    user["user_tenure_days"] = ((gu["ts"].max() - gu["ts"].min()) / DAY).reindex(user.index).fillna(0.0)
    tmp = df.assign(lp=item["item_log_pop"].to_numpy()[df["i"].to_numpy()])
    user["user_hist_logpop_mean"] = tmp.groupby("u")["lp"].mean().reindex(user.index).fillna(0.0)
    return user, item


# --------------------------------------------------------------------------- candidates
def _row_ranks(scores: np.ndarray) -> np.ndarray:
    """1 = best.  Masked (seen) items get the worst ranks."""
    order = np.argsort(-scores, axis=1)
    ranks = np.empty(order.shape, dtype=np.float32)
    rows = np.arange(scores.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, scores.shape[1] + 1, dtype=np.float32)[None, :]
    return ranks


def generate(
    models: dict,
    users: np.ndarray,
    seen: dict[int, np.ndarray],
    n_per_source: int,
    k_eval: int,
    sources=("pop", "knn", "mf", "deep"),
    chunk: int = 500,
) -> tuple[dict[str, dict[int, np.ndarray]], pd.DataFrame]:
    """Score users chunk-wise with every base model.

    Returns (top-``k_eval`` recommendations per model, candidate frame for the learned models).
    Already-seen (history) items are never recommended.
    """
    recs: dict[str, dict[int, np.ndarray]] = {name: {} for name in models}
    frames = []
    for s0 in range(0, len(users), chunk):
        ub = users[s0 : s0 + chunk]
        scores = {}
        for name, m in models.items():
            sc = m.score(ub).astype(np.float32)
            for row, u in enumerate(ub):
                sc[row, seen.get(int(u), np.empty(0, int))] = -np.inf
            scores[name] = sc
            top = topk_from_scores(sc, k_eval)
            recs[name].update({int(u): top[row] for row, u in enumerate(ub)})
        tops = {s: topk_from_scores(scores[s], n_per_source) for s in sources}
        rank_tab = {s: _row_ranks(scores[s]) for s in ("knn", "deep", "pop")}
        for row, u in enumerate(ub):
            items = np.unique(np.concatenate([tops[s][row] for s in sources]))
            n_src = sum(np.isin(items, tops[s][row]).astype(int) for s in sources)
            frames.append(
                pd.DataFrame(
                    {
                        "u": int(u),
                        "i": items,
                        "n_sources": n_src,
                        "knn_score": scores["knn"][row, items],
                        "deep_score": scores["deep"][row, items],
                        "mf_pred": scores["mf"][row, items],
                        "knn_rank": rank_tab["knn"][row, items],
                        "deep_rank": rank_tab["deep"][row, items],
                        "pop_rank": rank_tab["pop"][row, items],
                    }
                )
            )
    return recs, pd.concat(frames, ignore_index=True)


def attach_profiles(cand: pd.DataFrame, user: pd.DataFrame, item: pd.DataFrame) -> pd.DataFrame:
    cand = cand.join(user, on="u").join(item, on="i")
    cand["pop_gap"] = cand["item_log_pop"] - cand["user_hist_logpop_mean"]
    return cand


# --------------------------------------------------------------------------- learned models
class ContentProxyModel:
    """Gradient-boosted rating regressor on user/item attribute profiles (no IDs)."""

    name = "Content-proxy (GBM)"

    def __init__(self, features=CONTENT_FEATURES):
        self.features = list(features)
        self.model = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.15, random_state=SEED,
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "ContentProxyModel":
        self.model.fit(X[self.features], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(self.model.predict(X[self.features]), 1, 5)


class HybridRanker:
    """Learning-to-rank hybrid: GBM classifier over CF + latent + deep + content features."""

    name = "Hybrid LTR (GBM)"

    def __init__(self, features=HYBRID_FEATURES):
        self.features = list(features)
        self.model = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.15, random_state=SEED,
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "HybridRanker":
        self.model.fit(X[self.features], y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.features])[:, 1]


def rank_candidates(cand: pd.DataFrame, score: np.ndarray, k: int) -> dict[int, np.ndarray]:
    c = cand[["u", "i"]].assign(s=score).sort_values(["u", "s"], ascending=[True, False])
    return {u: g["i"].to_numpy()[:k] for u, g in c.groupby("u", sort=False)}
