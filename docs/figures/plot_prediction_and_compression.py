"""Build the README comparison from the committed reference result tables.

Run from any directory with Python and Matplotlib installed.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "reports" / "tables"
OUTPUT = Path(__file__).with_name("prediction_and_compression.png")


def rows(name):
    with (TABLES / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main():
    # Three model categories, matched test denominator; two compression rows.
    # Two zero-based bar panels and an exact-value compression summary make
    # the differing metric rankings visible without magnifying small deltas.
    # Consistent blue/gold/neutral colors supplement direct category labels.
    metrics = {row["model"]: row for row in rows("metrics.csv")}
    models = ["state_markov", "cascade_state_dag", "state_conditioned_workflow_graph"]
    labels = ["State-only", "Fixed cascade", "Joint state-prefix"]
    colors = ["#466D88", "#9AA2A9", "#B68A3E"]
    values = [metrics[model] for model in models]
    n_test = int(values[0]["n_test"])
    assert all(int(row["n_test"]) == n_test for row in values)
    cascade = rows("cascade_compression_summary.csv")[0]
    joint = rows("fusion_compression_summary.csv")[0]
    assert int(cascade["raw_steps"]) == int(joint["raw_steps"]) == n_test

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": "#25333D",
        "axes.labelcolor": "#46545F",
        "xtick.color": "#68747D",
        "ytick.color": "#25333D",
        "axes.edgecolor": "#AAB2B8",
        "axes.linewidth": 0.8,
        "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(12.6, 6.2), facecolor="white")
    grid = fig.add_gridspec(1, 2, left=0.155, right=0.975, top=0.73,
                           bottom=0.34, wspace=0.67)
    axes = [fig.add_subplot(grid[0, index]) for index in range(2)]
    specs = [
        ("Next-action accuracy", "Higher is better", "accuracy", 100, 110, 25, "%"),
        ("Negative log-likelihood", "Lower is better", "negative_log_likelihood", 1, 0.62, 0.2, ""),
    ]
    for ax, (title, direction, field, multiplier, limit, tick, unit) in zip(axes, specs):
        numbers = [float(row[field]) * multiplier for row in values]
        ax.barh(range(3), numbers, height=0.48, color=colors,
                edgecolor=colors, linewidth=0.8, zorder=3)
        ax.set_yticks(range(3), labels)
        ax.invert_yaxis()
        ax.set_xlim(0, limit)
        ax.set_ylim(2.65, -0.65)
        ax.xaxis.set_major_locator(MultipleLocator(tick))
        ax.grid(axis="x", color="#E6E9EC", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, pad=9)
        ax.tick_params(axis="x", length=3, labelsize=10)
        for edge in ["top", "right"]:
            ax.spines[edge].set_visible(False)
        ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=38)
        ax.text(0, 1.075, direction, transform=ax.transAxes, fontsize=10,
                color="#68747D")
        for position, number in enumerate(numbers):
            label = f"{number:.2f}{unit}" if unit else f"{number:.4f}"
            is_best = number == (max(numbers) if unit else min(numbers))
            ax.text(number + limit * 0.025, position, label, va="center",
                    fontsize=11, fontweight="bold" if is_best else "normal")

    fig.text(0.055, 0.945, "Prediction and workflow compression",
             fontsize=21, fontweight="bold", ha="left")
    fig.text(0.055, 0.90, f"synthetic-240-seed13  |  {n_test} held-out steps",
             fontsize=11, color="#68747D", ha="left")
    fig.add_artist(plt.Line2D([0.055, 0.975], [0.25, 0.25],
                             transform=fig.transFigure, color="#DDE2E6", lw=0.8))
    fig.text(0.055, 0.185, "Dictionary compression", fontsize=13,
             fontweight="bold", ha="left")
    fig.text(0.41, 0.185,
             f"Fixed cascade: {int(cascade['compressed_units'])} units",
             fontsize=13, ha="left")
    fig.text(0.71, 0.185,
             f"Joint: {int(joint['compressed_units'])} units",
             fontsize=13, ha="left")
    fig.text(0.055, 0.115,
             f"Both dictionaries represent {n_test} logged steps in the same number of units.",
             fontsize=11, color="#46545F", ha="left")
    fig.text(0.055, 0.065,
             "Dictionary units measure representation compression, not execution savings.",
             fontsize=10, color="#68747D", ha="left")
    fig.savefig(OUTPUT, dpi=180)
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
