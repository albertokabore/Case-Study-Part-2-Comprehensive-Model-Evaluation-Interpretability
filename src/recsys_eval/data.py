"""Data loading, cleaning and leakage-safe temporal splitting.

Dataset: Amazon Beauty ratings (Kaggle ``skillsmuggler/amazon-ratings``).
Columns: UserId, ProductId, Rating (1-5), Timestamp (unix seconds, day granularity).
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import KAGGLE_DATASET, RAW_FILE, Config

DAY = 86_400


# --------------------------------------------------------------------------- loading
def locate_raw_file() -> str:
    """Return the path of ratings_Beauty.csv, downloading it with kagglehub if absent."""
    if RAW_FILE.exists():
        return str(RAW_FILE)
    import kagglehub  # optional dependency, only needed for first download

    src_dir = kagglehub.dataset_download(KAGGLE_DATASET)
    src = next(p for p in __import__("pathlib").Path(src_dir).glob("*.csv"))
    RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, RAW_FILE)
    return str(RAW_FILE)


def load_raw(path: str | None = None) -> pd.DataFrame:
    path = path or locate_raw_file()
    df = pd.read_csv(
        path,
        dtype={"UserId": "string", "ProductId": "string", "Rating": "float32", "Timestamp": "int64"},
    )
    return df.rename(columns={"UserId": "user", "ProductId": "item", "Rating": "rating", "Timestamp": "ts"})


# --------------------------------------------------------------------------- cleaning
def clean(df: pd.DataFrame, cfg: Config, bot_fit_end: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Validate schema, remove duplicates/invalid rows and flag bot-like accounts.

    Returns the cleaned frame and an audit dictionary with every count removed.
    """
    audit: dict = {"raw_rows": int(len(df))}
    df = df.dropna(subset=["user", "item", "rating", "ts"])
    audit["rows_after_dropna"] = int(len(df))

    valid = df["rating"].between(1, 5) & (df["ts"] > 0)
    audit["invalid_rating_or_ts"] = int((~valid).sum())
    df = df[valid]

    before = len(df)
    # Keep the first observation: a later rating must not erase a training observation.
    df = df.sort_values("ts", kind="stable").drop_duplicates(["user", "item"], keep="first")
    audit["duplicate_user_item"] = int(before - len(df))

    # Freeze retrospective date boundaries BEFORE estimating the account screen.
    t_val = int(df["ts"].quantile(cfg.split.val_quantile))
    t_test = int(df["ts"].quantile(cfg.split.test_quantile))
    fit_end = t_val if bot_fit_end is None else bot_fit_end
    fit = df[df["ts"] < fit_end]
    audit["bot_fit_end_exclusive"] = int(fit_end)
    audit["bot_fit_rows"] = int(len(fit))

    # --- bot / abuse screen (day-level bursts + zero-variance bursts)
    day = fit["ts"] // DAY
    per_day = fit.groupby([fit["user"], day]).size()
    max_daily = per_day.groupby(level=0).max()
    rating_std = fit.groupby("user")["rating"].std().fillna(0.0)
    heavy_burst = max_daily[max_daily >= cfg.bots.max_ratings_per_day].index
    flat_burst = max_daily[
        (max_daily >= cfg.bots.burst_ratings_per_day) & (rating_std.reindex(max_daily.index) == 0)
    ].index
    bots = pd.Index(heavy_burst).union(pd.Index(flat_burst))
    audit["bot_users_heavy_burst"] = int(len(heavy_burst))
    audit["bot_users_flat_burst"] = int(len(flat_burst))
    audit["bot_users_total"] = int(len(bots))
    audit["bot_rows_removed"] = int(df["user"].isin(bots).sum())
    df = df[~df["user"].isin(bots)].reset_index(drop=True)
    df.attrs["temporal_cutoffs"] = (t_val, t_test)

    audit["clean_rows"] = int(len(df))
    audit["clean_users"] = int(df["user"].nunique())
    audit["clean_items"] = int(df["item"].nunique())
    return df, audit


def kcore(df: pd.DataFrame, min_user: int, min_item: int) -> pd.DataFrame:
    """Iteratively keep users with >= min_user and items with >= min_item interactions."""
    x = df
    while True:
        uc = x["user"].map(x["user"].value_counts())
        ic = x["item"].map(x["item"].value_counts())
        y = x[(uc >= min_user) & (ic >= min_item)]
        if len(y) == len(x):
            return y.reset_index(drop=True)
        x = y


# --------------------------------------------------------------------------- splitting
@dataclass
class Dataset:
    """Container for the leakage-safe splits.

    ``train``/``val``/``test`` contain only *warm* interactions (user and item both in the
    train k-core) and carry integer indices ``u``/``i``.  ``val_all``/``test_all`` keep every
    interaction of the window so cold-start can be quantified.
    """

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    val_all: pd.DataFrame
    test_all: pd.DataFrame
    full_train_window: pd.DataFrame
    user_ids: np.ndarray
    item_ids: np.ndarray
    t_val: int
    t_test: int
    t_end: int
    stats: dict = field(default_factory=dict)

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)


def build_dataset(df: pd.DataFrame, cfg: Config) -> Dataset:
    sc = cfg.split
    t_val, t_test = df.attrs.get("temporal_cutoffs", (
        int(df["ts"].quantile(sc.val_quantile)), int(df["ts"].quantile(sc.test_quantile))
    ))
    t_end = int(df["ts"].max())

    train_window = df[df["ts"] < t_val]
    val_all = df[(df["ts"] >= t_val) & (df["ts"] < t_test)].copy()
    test_all = df[df["ts"] >= t_test].copy()

    core = kcore(train_window, sc.min_user_train, sc.min_item_train)
    user_ids = np.sort(core["user"].unique())
    item_ids = np.sort(core["item"].unique())
    u_map = pd.Series(np.arange(len(user_ids)), index=user_ids)
    i_map = pd.Series(np.arange(len(item_ids)), index=item_ids)

    def encode(x: pd.DataFrame) -> pd.DataFrame:
        x = x[x["user"].isin(u_map.index) & x["item"].isin(i_map.index)].copy()
        x["u"] = u_map.loc[x["user"]].to_numpy()
        x["i"] = i_map.loc[x["item"]].to_numpy()
        return x.reset_index(drop=True)

    for w in (val_all, test_all):
        w["user_warm"] = w["user"].isin(u_map.index)
        w["item_warm"] = w["item"].isin(i_map.index)

    ds = Dataset(
        train=encode(core),
        val=encode(val_all),
        test=encode(test_all),
        val_all=val_all.reset_index(drop=True),
        test_all=test_all.reset_index(drop=True),
        full_train_window=train_window.reset_index(drop=True),
        user_ids=user_ids,
        item_ids=item_ids,
        t_val=t_val,
        t_test=t_test,
        t_end=t_end,
    )
    ds.stats = split_stats(ds)
    return ds


def split_stats(ds: Dataset) -> dict:
    def d(ts: int) -> str:
        return str(pd.to_datetime(ts, unit="s").date())

    s = {
        "train_start": d(int(ds.full_train_window["ts"].min())),
        "val_start": d(ds.t_val),
        "test_start": d(ds.t_test),
        "test_end": d(ds.t_end),
        "train_window_rows": int(len(ds.full_train_window)),
        "train_core_rows": int(len(ds.train)),
        "train_core_users": int(ds.n_users),
        "train_core_items": int(ds.n_items),
        "train_density": float(len(ds.train) / (ds.n_users * ds.n_items)),
    }
    for name, warm, allw in (("val", ds.val, ds.val_all), ("test", ds.test, ds.test_all)):
        s[f"{name}_window_rows"] = int(len(allw))
        s[f"{name}_warm_rows"] = int(len(warm))
        s[f"{name}_warm_users"] = int(warm["u"].nunique())
        s[f"{name}_share_cold_user_rows"] = float((~allw["user_warm"]).mean())
        s[f"{name}_share_cold_item_rows"] = float((~allw["item_warm"]).mean())
        s[f"{name}_share_warm_user_cold_item_rows"] = float((allw["user_warm"] & ~allw["item_warm"]).mean())
        s[f"{name}_share_fully_warm_rows"] = float((allw["user_warm"] & allw["item_warm"]).mean())
    return s


def add_normalised_ratings(x: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Explicit -> [0,1] scaling, per-user mean-centering and implicit/positive labels."""
    x = x.copy()
    x["rating_01"] = (x["rating"] - 1.0) / 4.0
    x["rating_centered"] = x["rating"] - x.groupby("u")["rating"].transform("mean")
    x["implicit"] = 1.0
    x["positive"] = (x["rating"] >= cfg.split.positive_threshold).astype("int8")
    return x
