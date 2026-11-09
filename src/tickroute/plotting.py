"""Flat, gradient-free dark-theme figure generator for TickRoute."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

BG_CANVAS = "#0B0D10"
BG_SURFACE = "#11151C"
BG_CELL_ZERO = "#11151C"
BG_CELL_ERR = "#23191D"
BG_CELL_DIAG = "#132A20"
BORDER_SUBTLE = "#242B35"
TEXT_PRIMARY = "#E6EDF3"
TEXT_MUTED = "#9BA4B5"
ACCENT_BLUE = "#4C8BF5"
ACCENT_GREEN = "#22C55E"
ACCENT_AMBER = "#EAB308"
ACCENT_RED = "#EF4444"
ACCENT_PURPLE = "#A855F7"


def _apply_flat_dark_style(ax: plt.Axes, fig: plt.Figure) -> None:
    fig.patch.set_facecolor(BG_CANVAS)
    ax.set_facecolor(BG_SURFACE)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(BORDER_SUBTLE)
        spine.set_linewidth(1.0)
    ax.title.set_color(TEXT_PRIMARY)
    ax.xaxis.label.set_color(TEXT_MUTED)
    ax.yaxis.label.set_color(TEXT_MUTED)


