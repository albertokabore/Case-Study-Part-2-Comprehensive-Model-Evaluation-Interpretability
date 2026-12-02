"""Accuracy, ranking, beyond-accuracy and business-proxy metrics.

All ranking metrics are computed *per user* so that paired statistical tests can be run on
them.  Business metrics are offline proxies: the dataset contains no clicks, prices or orders,
so (i) a "hit" (user later rated a recommended item) is used as an engagement/CTR proxy and
(ii) a positive hit (rated >= 4) is used as a satisfied-conversion proxy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp


# --------------------------------------------------------------------------- accuracy
def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


# --------------------------------------------------------------------------- ranking
def per_user_ranking(
    recs: dict[int, np.ndarray],
    truth: dict[int, set],
    k: int,
    positive_truth: dict[int, set] | None = None,
    negative_truth: dict[int, set] | None = None,
) -> pd.DataFrame:
    """Precision@k, Recall@k, NDCG@k, AP@k, Hit@k for every user in ``truth``.

    AP@k is normalised by min(|relevant|, k) (standard MAP@k definition).
    """
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    rows = []
    for u, rel in truth.items():
        r = recs.get(u, np.empty(0, dtype=int))[:k]
        hits = np.fromiter((it in rel for it in r), dtype=bool, count=len(r))
        n_hit = int(hits.sum())
        dcg = float((hits * discounts[: len(r)]).sum())
        idcg = float(discounts[: min(len(rel), k)].sum())
        prec_at = np.cumsum(hits) / np.arange(1, len(r) + 1) if len(r) else np.empty(0)
        ap = float((prec_at * hits).sum() / min(len(rel), k)) if len(r) else 0.0
        row = {
            "u": u,
            "precision": n_hit / k,
            "recall": n_hit / len(rel),
            "ndcg": dcg / idcg if idcg > 0 else 0.0,
            "map": ap,
            "hit": float(n_hit > 0),
            "n_relevant": len(rel),
        }
        if positive_truth is not None:
            pos = positive_truth.get(u, set())
            row["pos_hit"] = float(any(it in pos for it in r))
        if negative_truth is not None:
            neg = negative_truth.get(u, set())
            row["neg_hit"] = float(any(it in neg for it in r))
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- beyond accuracy
def catalog_coverage(recs: dict[int, np.ndarray], n_items: int, k: int) -> float:
    shown = np.unique(np.concatenate([r[:k] for r in recs.values()])) if recs else []
    return float(len(shown) / n_items)


def gini_exposure(recs: dict[int, np.ndarray], n_items: int, k: int) -> float:
    """Gini coefficient of item exposure (0 = perfectly even, 1 = one item gets everything)."""
    counts = np.bincount(np.concatenate([r[:k] for r in recs.values()]), minlength=n_items).astype(float)
    x = np.sort(counts)
    n = len(x)
    if x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def per_user_beyond_accuracy(
    recs: dict[int, np.ndarray],
    item_pop: np.ndarray,
    item_sim: "ItemCosine",
    k: int,
    long_tail_mask: np.ndarray,
) -> pd.DataFrame:
    """Novelty (mean self-information), intra-list diversity, mean popularity, long-tail share.

    ``item_pop`` is interaction counts in training; ``item_sim`` is an item-item cosine
    similarity computed from the training interaction matrix (model independent).
    """
    p = (item_pop + 1) / (item_pop.sum() + len(item_pop))
    self_info = -np.log2(p)
    rows = []
    for u, r in recs.items():
        r = np.asarray(r[:k])
        if len(r) == 0:
            continue
        sub = item_sim.block(r, r)
        n = len(r)
        mean_sim = (sub.sum() - np.trace(sub)) / (n * (n - 1)) if n > 1 else 0.0
        rows.append(
            {
                "u": u,
                "novelty": float(self_info[r].mean()),
                "ild": float(1.0 - mean_sim),
                "mean_pop": float(item_pop[r].mean()),
                "long_tail_share": float(long_tail_mask[r].mean()),
            }
        )
    return pd.DataFrame(rows)


class ItemCosine:
    """Item-item cosine similarity of binary interaction columns, computed on demand.

    Materialising the full n_items x n_items matrix is memory-hungry, so only the blocks needed
    for a given recommendation list / history are computed.
    """

    def __init__(self, train_matrix: sp.csr_matrix):
        x = (train_matrix > 0).astype(np.float32).tocsc()
        norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=0)).ravel())
        norms[norms == 0] = 1.0
        self.xn = (x @ sp.diags((1.0 / norms).astype(np.float32))).tocsc()

    def block(self, rows, cols) -> np.ndarray:
        rows, cols = np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)
        return (self.xn[:, rows].T @ self.xn[:, cols]).toarray()


def item_cosine(train_matrix: sp.csr_matrix) -> ItemCosine:
    return ItemCosine(train_matrix)


def truth_sets(df: pd.DataFrame, pos_thr: float = 4.0, neg_thr: float = 2.0):
    all_ = df.groupby("u")["i"].apply(set).to_dict()
    pos = df[df["rating"] >= pos_thr].groupby("u")["i"].apply(set).to_dict()
    neg = df[df["rating"] <= neg_thr].groupby("u")["i"].apply(set).to_dict()
    return all_, pos, neg


def topk_from_scores(scores: np.ndarray, k: int) -> np.ndarray:
    """Row-wise top-k indices of a dense score matrix, sorted by descending score."""
    part = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
    rows = np.arange(scores.shape[0])[:, None]
    order = np.argsort(-scores[rows, part], axis=1)
    return part[rows, order]
