"""Recommendation models.

Every model exposes:
    fit(train_df)                       train_df has integer columns u, i and rating, ts
    score(users) -> np.ndarray          dense (len(users), n_items) relevance scores
    predict(u, i) -> np.ndarray         explicit rating predictions (where meaningful)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch import nn

from .config import SEED


def interaction_matrix(df: pd.DataFrame, n_users: int, n_items: int, value: str = "rating") -> sp.csr_matrix:
    return sp.csr_matrix(
        (df[value].to_numpy(dtype=np.float32), (df["u"].to_numpy(), df["i"].to_numpy())),
        shape=(n_users, n_items),
    )


def _seed_all(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# =========================================================================== baselines
class Popularity:
    """Control / production baseline: most-rated items in the training window."""

    name = "Popularity"

    def __init__(self, n_users: int, n_items: int):
        self.n_users, self.n_items = n_users, n_items

    def fit(self, df: pd.DataFrame) -> "Popularity":
        self.counts = np.bincount(df["i"], minlength=self.n_items).astype(np.float32)
        self.mean = float(df["rating"].mean())
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.tile(np.log1p(self.counts), (len(users), 1))

    def predict(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        return np.full(len(u), self.mean, dtype=np.float32)


class BiasBaseline:
    """r_ui = mu + b_u + b_i, fitted by regularised alternating least squares."""

    name = "Bias baseline"

    def __init__(self, n_users: int, n_items: int, reg_u: float = 5.0, reg_i: float = 5.0, n_iter: int = 15):
        self.n_users, self.n_items = n_users, n_items
        self.reg_u, self.reg_i, self.n_iter = reg_u, reg_i, n_iter

    def fit(self, df: pd.DataFrame) -> "BiasBaseline":
        u, i, r = df["u"].to_numpy(), df["i"].to_numpy(), df["rating"].to_numpy(np.float64)
        self.mu = r.mean()
        bu, bi = np.zeros(self.n_users), np.zeros(self.n_items)
        cu = np.bincount(u, minlength=self.n_users)
        ci = np.bincount(i, minlength=self.n_items)
        for _ in range(self.n_iter):
            bi = np.bincount(i, weights=r - self.mu - bu[u], minlength=self.n_items) / (ci + self.reg_i)
            bu = np.bincount(u, weights=r - self.mu - bi[i], minlength=self.n_users) / (cu + self.reg_u)
        self.bu, self.bi = bu, bi
        return self

    def predict(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        return np.clip(self.mu + self.bu[u] + self.bi[i], 1, 5)

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.tile(self.bi.astype(np.float32), (len(users), 1)) + self.bu[users, None].astype(np.float32)


# =========================================================================== collaborative filtering
class ItemKNN:
    """Item-based collaborative filtering with shrunk cosine similarity (top-k neighbours)."""

    name = "Item-kNN CF"

    def __init__(self, n_users: int, n_items: int, k: int = 100, shrink: float = 10.0):
        self.n_users, self.n_items, self.k, self.shrink = n_users, n_items, k, shrink

    def fit(self, df: pd.DataFrame) -> "ItemKNN":
        self.R = interaction_matrix(df, self.n_users, self.n_items)
        self.X = (self.R > 0).astype(np.float32).tocsr()
        co = (self.X.T @ self.X).tocsr().astype(np.float32)
        norms = np.sqrt(co.diagonal())
        co.setdiag(0)
        co.eliminate_zeros()
        co = co.tocoo()
        sim = co.data / (norms[co.row] * norms[co.col] + self.shrink)
        full = sp.csr_matrix((sim, (co.row, co.col)), shape=co.shape)
        self.S = self._prune_topk(full, self.k)
        self.baseline = BiasBaseline(self.n_users, self.n_items).fit(df)
        return self

    @staticmethod
    def _prune_topk(m: sp.csr_matrix, k: int) -> sp.csr_matrix:
        rows, cols, vals = [], [], []
        for r in range(m.shape[0]):
            s, e = m.indptr[r], m.indptr[r + 1]
            if e == s:
                continue
            d, c = m.data[s:e], m.indices[s:e]
            if len(d) > k:
                idx = np.argpartition(-d, k)[:k]
                d, c = d[idx], c[idx]
            rows.append(np.full(len(d), r))
            cols.append(c)
            vals.append(d)
        return sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=m.shape
        )

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.asarray((self.X[users] @ self.S).todense(), dtype=np.float32)

    def predict(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        base = self.baseline.predict(u, i)
        out = base.copy()
        for n, (uu, ii) in enumerate(zip(u, i)):
            s, e = self.R.indptr[uu], self.R.indptr[uu + 1]
            hist_items, hist_r = self.R.indices[s:e], self.R.data[s:e]
            # S[h, j] holds the similarity of history item h to its neighbour j (same
            # orientation used by score()).
            sims = np.asarray(self.S[hist_items, ii].todense()).ravel()
            mask = sims > 0
            if mask.any():
                resid = hist_r[mask] - self.baseline.predict(np.full(mask.sum(), uu), hist_items[mask])
                out[n] = base[n] + (sims[mask] @ resid) / sims[mask].sum()
        return np.clip(out, 1, 5)


class ExplicitMF:
    """Biased matrix factorisation (Funk-SVD style) trained with Adam on explicit ratings."""

    name = "Matrix factorisation"

    def __init__(self, n_users: int, n_items: int, dim: int = 32, reg: float = 0.05,
                 epochs: int = 25, lr: float = 5e-3, batch: int = 4096):
        self.n_users, self.n_items = n_users, n_items
        self.dim, self.reg, self.epochs, self.lr, self.batch = dim, reg, epochs, lr, batch

    def fit(self, df: pd.DataFrame) -> "ExplicitMF":
        _seed_all()
        u = torch.as_tensor(df["u"].to_numpy(), dtype=torch.long)
        i = torch.as_tensor(df["i"].to_numpy(), dtype=torch.long)
        r = torch.as_tensor(df["rating"].to_numpy(), dtype=torch.float32)
        self.mu = float(r.mean())
        # sparse gradients: only the rows touched by a mini-batch are updated
        self.P = nn.Embedding(self.n_users, self.dim, sparse=True)
        self.Q = nn.Embedding(self.n_items, self.dim, sparse=True)
        self.bu = nn.Embedding(self.n_users, 1, sparse=True)
        self.bi = nn.Embedding(self.n_items, 1, sparse=True)
        for e in (self.P, self.Q):
            nn.init.normal_(e.weight, std=0.05)
        for e in (self.bu, self.bi):
            nn.init.zeros_(e.weight)
        params = [*self.P.parameters(), *self.Q.parameters(), *self.bu.parameters(), *self.bi.parameters()]
        opt = torch.optim.SparseAdam(params, lr=self.lr)
        g = torch.Generator().manual_seed(SEED)
        self.history = []
        for _ in range(self.epochs):
            perm = torch.randperm(len(r), generator=g)
            tot = 0.0
            for s in range(0, len(r), self.batch):
                b = perm[s : s + self.batch]
                pu, qi = self.P(u[b]), self.Q(i[b])
                pred = self.mu + self.bu(u[b]).squeeze(1) + self.bi(i[b]).squeeze(1) + (pu * qi).sum(1)
                loss = ((pred - r[b]) ** 2).mean() + self.reg * ((pu**2).sum(1) + (qi**2).sum(1)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            self.history.append(tot / len(r))
        with torch.no_grad():
            self.P_, self.Q_ = self.P.weight.numpy().copy(), self.Q.weight.numpy().copy()
            self.bu_, self.bi_ = self.bu.weight.numpy().ravel().copy(), self.bi.weight.numpy().ravel().copy()
        return self

    def predict(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        p = self.mu + self.bu_[u] + self.bi_[i] + (self.P_[u] * self.Q_[i]).sum(1)
        return np.clip(p, 1, 5)

    def score(self, users: np.ndarray) -> np.ndarray:
        return (self.mu + self.bu_[users, None] + self.bi_[None, :] + self.P_[users] @ self.Q_.T).astype(np.float32)

    @property
    def item_embeddings(self) -> np.ndarray:
        return self.Q_


# =========================================================================== deep learning
class _AttnNet(nn.Module):
    def __init__(self, n_items: int, dim: int, max_len: int, dropout: float):
        super().__init__()
        self.n_items = n_items
        self.item_emb = nn.Embedding(n_items + 1, dim, padding_idx=n_items)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.att_w = nn.Linear(dim, dim)
        self.att_v = nn.Linear(dim, 1, bias=False)
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.out_bias = nn.Parameter(torch.zeros(n_items))
        self.rating_head = nn.Sequential(nn.Linear(3 * dim, 64), nn.GELU(), nn.Linear(64, 1))
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.item_emb.weight, std=0.05)

    def user_rep(self, hist: torch.Tensor):
        e = self.drop(self.item_emb(hist))
        pos = self.pos_emb(torch.arange(hist.shape[1], device=hist.device))[None]
        logits = self.att_v(torch.tanh(self.att_w(e + pos))).squeeze(-1)
        logits = logits.masked_fill(hist == self.n_items, float("-inf"))
        a = torch.softmax(logits, dim=1)
        h = (a.unsqueeze(-1) * e).sum(1)
        return h + self.proj(h), a

    def item_logits(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.item_emb.weight[: self.n_items].T + self.out_bias

    def rating(self, h: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        e = self.item_emb(items)
        return 4.0 + self.rating_head(torch.cat([h, e, h * e], dim=1)).squeeze(1)


class AttentiveNeuralRec:
    """Deep sequential recommender with additive attention over the user's recent history.

    Multi-task: full-softmax next-item prediction (ranking) + rating regression (accuracy).
    The attention weights are exposed for interpretability (attention heatmaps).
    """

    name = "Attentive neural (DL)"

    def __init__(self, n_users: int, n_items: int, dim: int = 64, max_len: int = 20, epochs: int = 8,
                 lr: float = 3e-3, batch: int = 1024, rating_weight: float = 0.5, dropout: float = 0.2):
        self.n_users, self.n_items = n_users, n_items
        self.dim, self.max_len, self.epochs, self.lr, self.batch = dim, max_len, epochs, lr, batch
        self.rating_weight, self.dropout = rating_weight, dropout

    def _histories(self, df: pd.DataFrame) -> dict[int, np.ndarray]:
        df = df.sort_values(["u", "ts"], kind="stable")
        return {u: g["i"].to_numpy() for u, g in df.groupby("u")}

    def _pad(self, seqs: list[np.ndarray]) -> np.ndarray:
        out = np.full((len(seqs), self.max_len), self.n_items, dtype=np.int64)
        for n, s in enumerate(seqs):
            s = s[-self.max_len :]
            if len(s):
                out[n, -len(s) :] = s
        return out

    def fit(self, df: pd.DataFrame) -> "AttentiveNeuralRec":
        _seed_all()
        df = df.sort_values(["u", "ts"], kind="stable")
        hist_seqs, targets, ratings = [], [], []
        for _, g in df.groupby("u"):
            it, rt = g["i"].to_numpy(), g["rating"].to_numpy(np.float32)
            for k in range(1, len(it)):
                hist_seqs.append(it[max(0, k - self.max_len) : k])
                targets.append(it[k])
                ratings.append(rt[k])
        H = torch.as_tensor(self._pad(hist_seqs))
        T = torch.as_tensor(np.asarray(targets), dtype=torch.long)
        R = torch.as_tensor(np.asarray(ratings), dtype=torch.float32)
        self.net = _AttnNet(self.n_items, self.dim, self.max_len, self.dropout)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-6)
        ce = nn.CrossEntropyLoss()
        g = torch.Generator().manual_seed(SEED)
        self.history = []
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(T), generator=g)
            tot = 0.0
            for s in range(0, len(T), self.batch):
                b = perm[s : s + self.batch]
                h, _ = self.net.user_rep(H[b])
                loss = ce(self.net.item_logits(h), T[b]) + self.rating_weight * (
                    (self.net.rating(h, T[b]) - R[b]) ** 2
                ).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            self.history.append(tot / len(T))
        self.net.eval()
        self.user_hist = self._histories(df)
        return self

    def _user_tensor(self, users: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(self._pad([self.user_hist.get(int(u), np.empty(0, int)) for u in users]))

    @torch.no_grad()
    def score(self, users: np.ndarray) -> np.ndarray:
        out = []
        for s in range(0, len(users), 2048):
            h, _ = self.net.user_rep(self._user_tensor(users[s : s + 2048]))
            out.append(self.net.item_logits(h).numpy())
        return np.vstack(out).astype(np.float32)

    @torch.no_grad()
    def predict(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        h, _ = self.net.user_rep(self._user_tensor(u))
        return np.clip(self.net.rating(h, torch.as_tensor(i, dtype=torch.long)).numpy(), 1, 5)

    @torch.no_grad()
    def attention(self, user: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (history item indices, attention weights) for one user."""
        hist = self._user_tensor(np.array([user]))
        _, a = self.net.user_rep(hist)
        mask = hist[0] != self.n_items
        return hist[0][mask].numpy(), a[0][mask].numpy()
