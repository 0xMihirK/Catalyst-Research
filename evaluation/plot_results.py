"""
plot_results.py — Generate publication-quality evaluation plots.

Reads results JSON produced by run_evaluation.py and generates:
  1. Per-query bar charts (Precision, Recall, F1, Accuracy, P@10)
  2. Macro-averaged bar chart across all queries
  3. 11-point interpolated Precision-Recall curve (per-query + average)
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Segoe UI", "Helvetica", "Arial"],
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

PALETTE = ["#2b6cb0", "#c53030", "#38a169", "#d69e2e", "#805ad5"]
BG_COLOR = "#ffffff"
TEXT_COLOR = "#2d3748"

def _save(fig, path: str):
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [OK] Saved: {path}")

def plot_per_query_metrics(results: list[dict], out_dir: str):
    """One grouped-bar chart showing all five metrics per query."""
    metric_keys = ["precision", "recall", "f1_score", "accuracy", "precision_at_10"]
    labels = ["Precision", "Recall", "F1-Score", "Accuracy", "P@10"]

    queries = [r["query"][:50] + ("…" if len(r["query"]) > 50 else "") for r in results]
    n_queries = len(queries)
    n_metrics = len(metric_keys)

    x = np.arange(n_queries)
    width = 0.15

    fig, ax = plt.subplots(figsize=(max(10, n_queries * 2.5), 6), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    for i, (key, label) in enumerate(zip(metric_keys, labels)):
        values = [r["metrics"][key] for r in results]
        bars = ax.bar(x + i * width, values, width, label=label, color=PALETTE[i % len(PALETTE)], alpha=0.9, edgecolor="white", linewidth=0.3)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=TEXT_COLOR, fontweight="bold")

    ax.set_ylabel("Score", color=TEXT_COLOR, fontsize=12)
    ax.set_title("Retrieval Metrics per Query", color=TEXT_COLOR, fontsize=14, fontweight="bold", pad=15)
    ax.set_xticks(x + width * (n_metrics - 1) / 2)
    ax.set_xticklabels(queries, rotation=20, ha="right", fontsize=9, color=TEXT_COLOR)
    ax.set_ylim(0, 1.15)
    ax.tick_params(colors=TEXT_COLOR)
    ax.legend(loc="upper right", fontsize=9, facecolor="#f7fafc", edgecolor="#e2e8f0", labelcolor=TEXT_COLOR)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    for spine in ax.spines.values():
        spine.set_color("#cbd5e0")

    _save(fig, os.path.join(out_dir, "per_query_metrics.png"))

def plot_macro_avg(results: list[dict], out_dir: str):
    """Single bar chart of macro-averaged metrics."""
    metric_keys = ["precision", "recall", "f1_score", "accuracy", "precision_at_10"]
    labels = ["Precision", "Recall", "F1-Score", "Accuracy", "P@10"]

    avg_values = []
    for key in metric_keys:
        vals = [r["metrics"][key] for r in results]
        avg_values.append(sum(vals) / len(vals) if vals else 0.0)

    fig, ax = plt.subplots(figsize=(8, 5), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    bars = ax.bar(labels, avg_values, color=PALETTE, alpha=0.9, edgecolor="white", linewidth=0.4, width=0.55)
    for bar, v in zip(bars, avg_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{v:.3f}", ha="center", va="bottom", fontsize=11, color=TEXT_COLOR, fontweight="bold")

    ax.set_ylabel("Score", color=TEXT_COLOR, fontsize=12)
    ax.set_title(f"Macro-Averaged Retrieval Metrics  (n={len(results)} queries)",
                 color=TEXT_COLOR, fontsize=14, fontweight="bold", pad=15)
    ax.set_ylim(0, 1.15)
    ax.tick_params(colors=TEXT_COLOR)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    for spine in ax.spines.values():
        spine.set_color("#cbd5e0")

    _save(fig, os.path.join(out_dir, "macro_avg_metrics.png"))

def plot_precision_recall_curve(results: list[dict], out_dir: str):
    """
    11-point interpolated Precision-Recall curve.
    Plots ONLY the macro-averaged curve as requested.
    X-axis = Recall, Y-axis = Precision.
    """
    fig, ax = plt.subplots(figsize=(8, 6), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    recall_levels = [i / 10 for i in range(11)]
    all_precisions = []

    for r in results:
        recall_pt = r["metrics"].get("recall", 0)
        precision_pt = r["metrics"].get("precision", 0)
        
        precisions = [precision_pt if rec <= recall_pt else 0.0 for rec in recall_levels]
        all_precisions.append(precisions)

    if all_precisions:
        avg_precisions = [
            sum(p[i] for p in all_precisions) / len(all_precisions)
            for i in range(len(recall_levels))
        ]
        ax.plot(recall_levels, avg_precisions, marker="s", markersize=6,
                linewidth=3.0, color="#e53e3e", label="Macro Average", zorder=10)
        
        ax.fill_between(recall_levels, avg_precisions, alpha=0.1, color="#e53e3e")

    ax.set_xlabel("Recall", color=TEXT_COLOR, fontsize=12, fontweight="bold")
    ax.set_ylabel("Precision", color=TEXT_COLOR, fontsize=12, fontweight="bold")
    ax.set_title("11-Point Interpolated Precision-Recall Curve (Macro Average)",
                 color=TEXT_COLOR, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.10)
    ax.tick_params(colors=TEXT_COLOR)
    ax.legend(loc="lower left", fontsize=10, facecolor="#f7fafc", edgecolor="#e2e8f0", labelcolor=TEXT_COLOR)
    ax.grid(True, alpha=0.3, color="#cbd5e0", linestyle="--")
    for spine in ax.spines.values():
        spine.set_color("#cbd5e0")

    _save(fig, os.path.join(out_dir, "precision_recall_curve.png"))

def generate_all_plots(results_path: str, out_dir: str):
    """Load results JSON and generate all plots."""
    with open(results_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = data.get("per_query_results", [])
    if not results:
        print("No results to plot.")
        return

    os.makedirs(out_dir, exist_ok=True)
    print(f"\nGenerating plots from {len(results)} query results...")

    plot_per_query_metrics(results, out_dir)
    plot_macro_avg(results, out_dir)
    plot_precision_recall_curve(results, out_dir)

    print(f"\nAll plots saved to: {out_dir}")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_path = os.path.join(base_dir, "results", "pipeline_evaluation_results.json")
    plots_dir = os.path.join(base_dir, "results", "plots")
    generate_all_plots(results_path, plots_dir)
