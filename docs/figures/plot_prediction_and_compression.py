"""Build the README overview from the committed reference tables and metadata.

Run from any directory with Python and Matplotlib installed.
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "reports" / "tables"
OUTPUT = Path(__file__).with_name("prediction_and_compression.png")


def rows(name):
    with (TABLES / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def style_axis(ax, positions, labels, limit, ticks):
    ax.set_yticks(positions, labels)
    ax.set_xlim(0, limit)
    ax.set_xticks(ticks)
    ax.invert_yaxis()
    ax.grid(axis="x", color="#E6E9EC", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=8, labelsize=12)
    ax.tick_params(axis="x", length=3, labelsize=11)
    for edge in ["top", "right"]:
        ax.spines[edge].set_visible(False)


def main():
    # Chart contract: compare all seven predictors in development order, then
    # compare three fragment dictionaries against their shared raw-step count.
    # Both horizontal bar panels start at zero; exact labels carry the values.
    # One blue root plus a neutral raw-log reference, without a color legend.
    # Deliver a static README image, checked at approximately 850 pixels wide.
    metrics = {row["model"]: row for row in rows("metrics.csv")}
    models = [
        "majority", "bigram_previous_tool", "state_markov",
        "second_order_state", "dag_workflow_graph", "cascade_state_dag",
        "state_conditioned_workflow_graph",
    ]
    labels = [
        "Majority", "Previous tool", "State-only", "Second-order state",
        "Prefix DAG", "Fixed cascade", "Joint state-prefix",
    ]
    values = [metrics[model] for model in models]
    n_test = int(values[0]["n_test"])
    assert all(int(row["n_test"]) == n_test for row in values)
    dictionaries = [rows(name)[0] for name in [
        "dag_compression_summary.csv", "cascade_compression_summary.csv",
        "fusion_compression_summary.csv",
    ]]
    assert all(int(row["raw_steps"]) == n_test for row in dictionaries)
    metadata = json.loads((ROOT / "reports" / "reference_run.json").read_text(encoding="utf-8"))
    assert metadata["test_examples"] == n_test
    state_nll = float(metrics["state_markov"]["negative_log_likelihood"])
    joint_nll = float(metrics["state_conditioned_workflow_graph"]["negative_log_likelihood"])

    ink, blue, neutral = "#25333D", "#46799B", "#BBC3CA"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12, "text.color": ink,
        "axes.labelcolor": "#46545F", "xtick.color": "#68747D",
        "ytick.color": ink, "axes.edgecolor": "#AAB2B8",
        "axes.linewidth": 0.8, "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(12.6, 6.8), facecolor="white")
    left = fig.add_axes([0.19, 0.285, 0.32, 0.485])
    right = fig.add_axes([0.72, 0.285, 0.25, 0.485])

    accuracies = [100 * float(row["accuracy"]) for row in values]
    left.barh(range(len(models)), accuracies, height=0.56,
              color=blue, edgecolor=blue, linewidth=0.8, zorder=3)
    style_axis(left, range(len(models)), labels, 114, [0, 25, 50, 75, 100])
    left.set_ylim(6.65, -0.65)
    left.set_xlabel("Accuracy (%)", labelpad=9)
    for position, number in enumerate(accuracies):
        left.text(number + 2.0, position, f"{number:.2f}%", va="center", fontsize=11.5)

    units = [n_test] + [int(row["compressed_units"]) for row in dictionaries]
    compression_labels = ["Raw log", "DAG dictionary", "Cascade dictionary", "Joint dictionary"]
    right.barh(range(4), units, height=0.5, color=[neutral, blue, blue, blue],
               edgecolor=[neutral, blue, blue, blue], linewidth=0.8, zorder=3)
    limit = n_test * 1.14
    style_axis(right, range(4), compression_labels, limit, [0, 250, 500])
    right.set_ylim(3.7, -0.7)
    right.set_xlabel("Representation units", labelpad=9)
    for position, number in enumerate(units):
        right.text(number + limit * 0.025, position, f"{number}", va="center", fontsize=12)

    fig.text(0.045, 0.945, "Prediction and workflow compression", fontsize=21,
             fontweight="bold", ha="left")
    fig.text(0.045, 0.897,
             f"{metadata['n_traces']} synthetic traces  /  {n_test} test steps  /  seed {metadata['seed']}",
             fontsize=12, color="#68747D", ha="left")
    for x, title, subtitle in [
        (0.19, "Next-action accuracy", "Seven models; higher is better"),
        (0.72, "Dictionary compression", "Fewer units; same logged steps"),
    ]:
        fig.text(x, 0.825, title, fontsize=13.5, fontweight="bold", ha="left")
        fig.text(x, 0.79, subtitle, fontsize=10.5, color="#68747D", ha="left")

    fig.add_artist(plt.Line2D([0.045, 0.97], [0.18, 0.18],
                             transform=fig.transFigure, color="#DDE2E6", lw=0.8))
    fig.text(0.045, 0.127,
             f"Probability loss (NLL):  State-only {state_nll:.4f}  <  Joint {joint_nll:.4f}",
             fontsize=13, fontweight="bold", ha="left")
    fig.text(0.045, 0.084,
             "Lower NLL is better. Accuracy alone does not describe probability quality.",
             fontsize=11, color="#46545F", ha="left")
    fig.text(0.045, 0.035,
             "Compression counts representation units, not measured execution savings.  Source: reports/tables/",
             fontsize=10.5, color="#68747D", ha="left")
    fig.savefig(OUTPUT, dpi=180)
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
