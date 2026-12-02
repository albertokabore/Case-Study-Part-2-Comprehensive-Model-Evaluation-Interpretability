"""Central configuration for the evaluation study.

Every random process in the project is seeded from ``SEED`` so that the notebook,
the report and the tests are reproducible end to end.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_FILE = DATA_DIR / "ratings_Beauty.csv"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
REPORT_DIR = PROJECT_ROOT / "reports" / "smoke" if os.environ.get("RECSYS_SMOKE") == "1" else PROJECT_ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
RESULT_DIR = REPORT_DIR / "results"

KAGGLE_DATASET = "skillsmuggler/amazon-ratings"

SEED = 42


@dataclass(frozen=True)
class SplitConfig:
    """Global temporal split + train-only k-core filter (prevents look-ahead leakage)."""

    val_quantile: float = 0.80  # interactions before this time quantile -> train
    test_quantile: float = 0.90  # between val and test quantile -> validation; rest -> test
    min_user_train: int = 3  # k-core thresholds applied to the TRAIN window only
    min_item_train: int = 5
    positive_threshold: float = 4.0  # rating >= 4 is treated as positive (thumbs-up)
    negative_threshold: float = 2.0  # rating <= 2 is treated as negative (thumbs-down)


@dataclass(frozen=True)
class BotConfig:
    """Rule-based screen for automated / abusive rating behaviour.

    The dataset has day-level timestamps only, so bursts are measured per user-day.
    """

    max_ratings_per_day: int = 20  # screening heuristic; does not establish automation
    burst_ratings_per_day: int = 10  # a smaller burst ...
    # ... is flagged only if the account never varies its rating (zero variance)


@dataclass(frozen=True)
class EvalConfig:
    k: int = 10
    k_list: tuple = (5, 10, 20)
    n_candidates_per_source: int = 50
    n_bootstrap: int = 2000
    alpha: float = 0.05


@dataclass(frozen=True)
class Config:
    split: SplitConfig = field(default_factory=SplitConfig)
    bots: BotConfig = field(default_factory=BotConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    seed: int = SEED


def ensure_dirs() -> None:
    for d in (DATA_DIR, ARTIFACT_DIR, FIG_DIR, RESULT_DIR):
        d.mkdir(parents=True, exist_ok=True)
