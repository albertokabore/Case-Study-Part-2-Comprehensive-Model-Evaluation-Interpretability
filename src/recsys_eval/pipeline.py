"""Orchestration helpers shared by the notebook (keeps notebook cells short and readable)."""
from __future__ import annotations

import pickle
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import models as M

BASE_NAMES = {
    "pop": "Popularity",
    "bias": "Bias baseline",
    "knn": "Item-kNN CF",
    "mf": "Matrix factorisation",
    "deep": "Attentive neural (DL)",
}


def fit_base_models(train: pd.DataFrame, n_users: int, n_items: int, mf_epochs: int = 25,
                    deep_epochs: int = 6, verbose: bool = True, cache: Path | None = None) -> dict:
    """Fit all base models.  If ``cache`` is given, a previously fitted set is re-used when the
    training data fingerprint and settings match (avoids re-training after a later failure)."""
    digest = hashlib.sha256(pd.util.hash_pandas_object(
        train[["u", "i", "rating", "ts"]], index=False
    ).to_numpy().tobytes()).hexdigest()
    model_digest = hashlib.sha256(Path(M.__file__).read_bytes()).hexdigest()
    key = (digest, model_digest, n_users, n_items, mf_epochs, deep_epochs)
    if cache is not None and Path(cache).exists():
        with open(cache, "rb") as fh:
            cached = pickle.load(fh)
        if cached.get("_key") == key:
            if verbose:
                print(f"  loaded cached models from {cache}")
            return cached
    out, timings = {}, {}
    specs = {
        "pop": lambda: M.Popularity(n_users, n_items),
        "bias": lambda: M.BiasBaseline(n_users, n_items),
        "knn": lambda: M.ItemKNN(n_users, n_items),
        "mf": lambda: M.ExplicitMF(n_users, n_items, epochs=mf_epochs),
        "deep": lambda: M.AttentiveNeuralRec(n_users, n_items, epochs=deep_epochs),
    }
    for name, make in specs.items():
        t = time.time()
        out[name] = make().fit(train)
        timings[name] = time.time() - t
        if verbose:
            print(f"  fitted {BASE_NAMES[name]:<24s} in {timings[name]:6.1f}s")
    out["_timings"] = timings
    out["_key"] = key
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as fh:
            pickle.dump(out, fh)
    return out


def models_only(fitted: dict) -> dict:
    return {k: v for k, v in fitted.items() if not k.startswith("_")}


def seen_items(df: pd.DataFrame) -> dict[int, np.ndarray]:
    return {int(u): g.to_numpy() for u, g in df.groupby("u")["i"]}
