"""Consistent, accessible plotting defaults (static matplotlib figures for notebook + report).

Colours follow the entity (model), never its rank, using a validated categorical order.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

from .config import FIG_DIR

CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ_CMAP = "Blues"
DIVERGING = ("#257de0", "#bdbdbd", "#ec4647")
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

MODEL_ORDER = [
    "Popularity",
    "Bias baseline",
    "Item-kNN CF",
    "Matrix factorisation",
    "Content-proxy (GBM)",
    "Attentive neural (DL)",
    "Hybrid LTR (GBM)",
]
MODEL_COLORS = dict(zip(MODEL_ORDER, CATEGORICAL))
ARM_COLORS = {"control": CATEGORICAL[0], "treatment": CATEGORICAL[1]}


def setup() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.edgecolor": "#bdbdbd",
            "axes.labelcolor": TEXT,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "text.color": TEXT,
            "legend.frameon": False,
            "lines.linewidth": 2,
            "axes.prop_cycle": mpl.cycler(color=CATEGORICAL),
        }
    )


def save(fig: plt.Figure, name: str) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    return str(path)
