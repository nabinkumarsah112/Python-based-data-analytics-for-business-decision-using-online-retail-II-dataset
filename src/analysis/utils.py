"""Shared helpers for the analysis modules: output writers and plot style."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from src import config  # noqa: E402

PALETTE = ["#1f4e79", "#c0504d", "#4f9d69", "#e0a030", "#7f6ba8", "#5aa5c8", "#8c564b", "#7f7f7f"]


def _font() -> list[str]:
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    return ["Arial"] if "Arial" in available else ["DejaVu Sans"]


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", palette=PALETTE)
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 200,
        "font.family": _font(),
        "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def save_json(obj: dict, name: str) -> None:
    (config.RESULTS_DIR / f"{name}.json").write_text(json.dumps(obj, indent=2, default=_default), encoding="utf-8")


def load_json(name: str) -> dict:
    return json.loads((config.RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> None:
    df.to_csv(config.TABLES_DIR / f"{name}.csv", index=index)


def save_fig(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def gbp(x, pos=None) -> str:
    return f"£{x/1e6:.1f}M" if abs(x) >= 1e6 else f"£{x/1e3:.0f}k"
