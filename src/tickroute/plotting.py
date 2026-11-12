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


def plot_flat_confusion_matrix(
    labels: list[str],
    matrix: list[list[int]],
    title: str,
    out_path: Path,
) -> None:
    """Render a discrete, zero-gradient flat dark-theme confusion matrix."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(labels)
    mat = np.asarray(matrix, dtype=int)

    fig, ax = plt.subplots(figsize=(max(5.8, n * 1.15), max(4.8, n * 0.92)), dpi=180)
    _apply_flat_dark_style(ax, fig)

    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)

    for row_i in range(n):
        row_sum = max(int(mat[row_i].sum()), 1)
        for col_j in range(n):
            val = int(mat[row_i, col_j])
            if row_i == col_j:
                fill = BG_CELL_DIAG
                txt_color = ACCENT_GREEN
            elif val > 0:
                fill = BG_CELL_ERR
                txt_color = TEXT_PRIMARY
            else:
                fill = BG_CELL_ZERO
                txt_color = TEXT_MUTED

            rect = Rectangle(
                (col_j - 0.5, row_i - 0.5),
                1.0,
                1.0,
                facecolor=fill,
                edgecolor=BORDER_SUBTLE,
                linewidth=1.0,
            )
            ax.add_patch(rect)
            pct = 100.0 * val / row_sum
            ax.text(
                col_j,
                row_i - 0.08,
                f"{val}",
                ha="center",
                va="center",
                fontsize=10.5,
                fontweight="bold",
                color=txt_color,
            )
            ax.text(
                col_j,
                row_i + 0.22,
                f"({pct:.0f}%)",
                ha="center",
                va="center",
                fontsize=7.5,
                color=TEXT_MUTED,
            )

    short_labels = [lbl.replace("access_and_accounts", "access &\naccts") for lbl in labels]
    ax.set_xticks(range(n))
    ax.set_xticklabels(short_labels, fontsize=8.5, color=TEXT_PRIMARY)
    ax.set_yticks(range(n))
    ax.set_yticklabels(short_labels, fontsize=8.5, color=TEXT_PRIMARY)
    ax.set_xlabel("Predicted Label", fontsize=10, labelpad=8)
    ax.set_ylabel("True Label", fontsize=10, labelpad=8)
    ax.set_title(title.replace(" — ", "\n"), fontsize=10.5, fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=BG_CANVAS)
    plt.close(fig)


def plot_error_breakdown(cause_counts: dict[str, int], out_path: Path) -> None:
    """Plot 20-ticket error analysis breakdown with solid flat dark bars."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(cause_counts.keys())
    counts = list(cause_counts.values())
    colors = [ACCENT_AMBER, ACCENT_RED, ACCENT_BLUE, ACCENT_PURPLE][: len(labels)]

    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=180)
    _apply_flat_dark_style(ax, fig)

    y = np.arange(len(labels))
    bars = ax.barh(y, counts, height=0.52, color=colors, edgecolor=BG_CANVAS, linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([lbl.replace("_", " ").title() for lbl in labels], fontsize=9.5, color=TEXT_PRIMARY)
    ax.invert_yaxis()
    ax.set_xlabel("Ticket Count (out of 20 sampled misclassifications)", fontsize=9.5)
    ax.set_title("Error Analysis Breakdown by Root Cause", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlim(0, max(counts, default=1) + 3)
    ax.grid(axis="x", color=BORDER_SUBTLE, linestyle="-", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)

    for bar, count in zip(bars, counts):
        ax.text(
            count + 0.3,
            bar.get_y() + bar.get_height() / 2.0,
            f"{count}",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color=TEXT_PRIMARY,
        )

    fig.tight_layout()
    fig.savefig(out_path, facecolor=BG_CANVAS)
    plt.close(fig)


def plot_banner(out_path: Path) -> None:
    """Render a crisp, zero-gradient flat dark-theme project banner."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12.0, 3.6), dpi=180)
    fig.patch.set_facecolor(BG_CANVAS)
    ax.set_facecolor(BG_CANVAS)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    ax.add_patch(Rectangle((0.15, 0.15), 11.7, 3.3, facecolor=BG_SURFACE, edgecolor=BORDER_SUBTLE, linewidth=1.5))
    ax.add_patch(Rectangle((0.15, 0.15), 0.12, 3.3, facecolor=ACCENT_BLUE, edgecolor="none"))

    ax.add_patch(Rectangle((0.6, 2.55), 0.56, 0.56, facecolor=ACCENT_BLUE, edgecolor="#60A5FA", linewidth=1.0))
    ax.text(0.88, 2.83, "TR", ha="center", va="center", fontsize=14, fontweight="bold", color="#FFFFFF", family="monospace")

    ax.text(1.35, 2.90, "TickRoute", ha="left", va="center", fontsize=24, fontweight="bold", color=TEXT_PRIMARY)
    ax.text(
        1.35,
        2.53,
        "LoRA / PEFT Support Ticket Routing & Priority Classification · Qwen2.5-0.5B-Instruct",
        ha="left",
        va="center",
        fontsize=11.5,
        color=TEXT_MUTED,
    )

    cards = [
        ("CATEGORY MACRO-F1", "0.9475", "+49.8 pts vs baseline", ACCENT_BLUE),
        ("TEST ACCURACY", "95.51%", "468 held-out tickets", ACCENT_GREEN),
        ("JSON PARSE RATE", "99.36%", "100% at rank r=8", ACCENT_AMBER),
        ("TRAINABLE PARAMS", "2.16M", "0.436% (LoRA r=16)", ACCENT_PURPLE),
    ]
    card_w = 2.62
    gap = 0.24
    start_x = 0.60
    for idx, (title, val, sub, color) in enumerate(cards):
        cx = start_x + idx * (card_w + gap)
        ax.add_patch(Rectangle((cx, 0.45), card_w, 1.65, facecolor=BG_CANVAS, edgecolor=BORDER_SUBTLE, linewidth=1.2))
        ax.add_patch(Rectangle((cx, 2.04), card_w, 0.06, facecolor=color, edgecolor="none"))
        ax.text(cx + 0.18, 1.78, title, ha="left", va="center", fontsize=8.5, fontweight="bold", color=TEXT_MUTED)
        ax.text(cx + 0.18, 1.24, val, ha="left", va="center", fontsize=21, fontweight="bold", color=TEXT_PRIMARY, family="monospace")
        ax.text(cx + 0.18, 0.72, sub, ha="left", va="center", fontsize=9.0, color=color)

    fig.savefig(out_path, facecolor=BG_CANVAS, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
