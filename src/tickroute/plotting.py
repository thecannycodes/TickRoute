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


def plot_model_comparison(comparison_rows: list[dict[str, Any]], out_path: Path) -> None:
    """Plot Category Macro-F1, Priority Macro-F1, and JSON Parse Rate as solid flat bars."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [row["label"] for row in comparison_rows]
    cat_f1 = [row["category_macro_f1"] * 100.0 for row in comparison_rows]
    pri_f1 = [row["priority_macro_f1"] * 100.0 for row in comparison_rows]
    parse_rate = [row["parse_success_rate"] * 100.0 for row in comparison_rows]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.8, 4.6), dpi=180)
    _apply_flat_dark_style(ax, fig)

    b1 = ax.bar(x - width, cat_f1, width, label="Category Macro-F1 (%)", color=ACCENT_BLUE, edgecolor=BG_CANVAS, linewidth=0.8)
    b2 = ax.bar(x, pri_f1, width, label="Priority Macro-F1 (%)", color=ACCENT_GREEN, edgecolor=BG_CANVAS, linewidth=0.8)
    b3 = ax.bar(x + width, parse_rate, width, label="JSON Parse Rate (%)", color=ACCENT_AMBER, edgecolor=BG_CANVAS, linewidth=0.8)

    ax.set_ylabel("Score (%)", fontsize=10)
    ax.set_title("Held-Out Test Comparison: Prompted Baseline vs LoRA Fine-Tuning", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, color=TEXT_PRIMARY)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", color=BORDER_SUBTLE, linestyle="-", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.5,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=TEXT_PRIMARY,
                fontweight="bold",
            )

    leg = ax.legend(frameon=True, facecolor=BG_CANVAS, edgecolor=BORDER_SUBTLE, labelcolor=TEXT_PRIMARY, fontsize=8.5, loc="upper left")
    leg.get_frame().set_linewidth(1.0)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=BG_CANVAS)
    plt.close(fig)


def plot_ablation_curve(ablation_data: dict[str, Any], out_path: Path) -> None:
    """Plot LoRA rank ablation (r = 4, 8, 16, 32) accuracy & macro-F1 vs trainable parameters."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    runs = sorted(ablation_data["runs"], key=lambda r: r["rank"])
    ranks = [f"r={r['rank']}\n({r['trainable_params']/1e6:.2f}M)" for r in runs]
    x = np.arange(len(runs))

    cat_acc = [r["val_category_accuracy"] * 100.0 for r in runs]
    cat_f1 = [r["val_category_macro_f1"] * 100.0 for r in runs]
    pri_acc = [r["val_priority_accuracy"] * 100.0 for r in runs]
    pri_f1 = [r["val_priority_macro_f1"] * 100.0 for r in runs]

    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=180)
    _apply_flat_dark_style(ax, fig)

    ax.plot(x, cat_acc, marker="o", linewidth=2.2, markersize=7, color=ACCENT_BLUE, label="Category Accuracy (%)")
    ax.plot(x, cat_f1, marker="s", linewidth=2.2, markersize=6.5, color=ACCENT_PURPLE, label="Category Macro-F1 (%)")
    ax.plot(x, pri_acc, marker="^", linewidth=2.2, markersize=7, color=ACCENT_GREEN, label="Priority Accuracy (%)")
    ax.plot(x, pri_f1, marker="D", linewidth=2.2, markersize=6, color=ACCENT_AMBER, label="Priority Macro-F1 (%)")

    for i in range(len(runs)):
        ax.text(x[i], cat_f1[i] + 1.4, f"{cat_f1[i]:.1f}%", ha="center", fontsize=8, color=TEXT_PRIMARY)
        ax.text(x[i], pri_f1[i] - 3.2, f"{pri_f1[i]:.1f}%", ha="center", fontsize=8, color=TEXT_MUTED)

    all_vals = cat_acc + cat_f1 + pri_acc + pri_f1
    ymin = max(0.0, min(all_vals) - 10.0)
    ymax = min(102.0, max(all_vals) + 8.0)
    ax.set_ylim(ymin, ymax)
    ax.set_xticks(x)
    ax.set_xticklabels(ranks, fontsize=9, color=TEXT_PRIMARY)
    ax.set_xlabel("LoRA Rank & Trainable Parameter Count", fontsize=10, labelpad=8)
    ax.set_ylabel("Validation Score (%)", fontsize=10)
    ax.set_title("LoRA Rank Ablation (r = 4, 8, 16, 32): Score vs Trainable Parameters", fontsize=12, fontweight="bold", pad=12)
    ax.grid(True, color=BORDER_SUBTLE, linestyle="-", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)

    leg = ax.legend(
        frameon=True,
        facecolor=BG_CANVAS,
        edgecolor=BORDER_SUBTLE,
        labelcolor=TEXT_PRIMARY,
        fontsize=8.5,
        loc="center right",
        bbox_to_anchor=(0.98, 0.70),
    )
    leg.get_frame().set_linewidth(1.0)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=BG_CANVAS)
    plt.close(fig)


