"""Show paired exact-risk differences and their selection-error decomposition."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np


SCENARIOS = {"single_signal": "One relevant feature", "interaction": "Two-feature XOR"}
COLORS = {100: "#c65b32", 1000: "#146f83"}


def save(fig, path: Path):
    for extension in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{extension}"), dpi=180)
    plt.close(fig)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.axhline(0, color="#222222", linewidth=1)


def plot_study(directory: Path):
    with (directory / "comparison.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    figures = directory / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5), layout="constrained", sharey=True)
    fig.suptitle("Does restricting the candidate bank improve validation selection?", fontweight="bold", fontsize=13)
    for ax, scenario in zip(axes, SCENARIOS):
        style(ax)
        ax.set_title(SCENARIOS[scenario], fontsize=11)
        for n, color in COLORS.items():
            selected = sorted((r for r in rows if r["scenario"] == scenario and int(r["n_train"]) == n),
                              key=lambda r: int(r["n_validation"]))
            x = np.array([int(r["n_validation"]) for r in selected], dtype=float)
            centers = np.array([float(r["risk_difference_mean"]) for r in selected])
            lower = np.array([float(r["ci95_low"]) for r in selected])
            upper = np.array([float(r["ci95_high"]) for r in selected])
            # A small display offset separates intervals at the same sample size.
            x *= 0.96 if n == 100 else 1.04
            ax.plot(x, centers, "o-", color=color, label=f"Training n = {n:,}", linewidth=1.8)
            ax.vlines(x, lower, upper, color=color, linewidth=1.2)
            ax.plot(x, lower, "_", color=color, markersize=8)
            ax.plot(x, upper, "_", color=color, markersize=8)
        ax.set_xscale("log")
        ax.set_xticks((20, 100, 500), ("20", "100", "500"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Validation decisions")
        ax.legend(fontsize=9)
    axes[0].set_ylabel("Population NLL difference (nats)\nregularized − validation only")
    fig.supxlabel("Below zero favors regularization; 30 paired seeds, pointwise 95% bootstrap intervals", fontsize=9)
    save(fig, figures / "validation_risk_difference")

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.4), layout="constrained")
    fig.suptitle("Selection gains compete with the cost of excluding candidates", fontweight="bold", fontsize=13)
    for row_index, n in enumerate(COLORS):
        for col_index, scenario in enumerate(SCENARIOS):
            ax = axes[row_index, col_index]
            selected = sorted((r for r in rows if r["scenario"] == scenario and int(r["n_train"]) == n),
                              key=lambda r: int(r["n_validation"]))
            x = np.arange(len(selected))
            restriction = np.array([float(r["restriction_cost_mean"]) for r in selected])
            path_error = np.array([float(r["regularized_selection_regret_mean"]) for r in selected])
            full_error = np.array([float(r["validation_selection_regret_mean"]) for r in selected])
            delta = [float(r["risk_difference_mean"]) for r in selected]
            ax.bar(x, restriction, width=0.46, color="#c65b32", label="Excluded-candidate cost")
            ax.bar(x, path_error, bottom=restriction, width=0.46, color="#a5adb5", label="Shortlist selection error")
            ax.bar(x, -full_error, width=0.46, color="#146f83", label="Minus full-bank selection error")
            ax.plot(x, delta, "D", color="#222222", markersize=5, label="Net risk difference")
            style(ax)
            ax.set_title(f"{SCENARIOS[scenario]} · training n = {n:,}", fontsize=11)
            ax.set_xticks(x, [r["n_validation"] for r in selected])
            ax.set_xlabel("Validation decisions")
            ax.set_ylabel("Mean contribution to NLL difference")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=9)
    save(fig, figures / "selection_gap_decomposition")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/selection_validation"))
    args = parser.parse_args()
    plot_study(args.input_dir)
    print(f"Saved two PNG/PDF figures in {args.input_dir / 'figures'}")
