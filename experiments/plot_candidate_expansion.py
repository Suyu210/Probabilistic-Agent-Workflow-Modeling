"""Plot the frozen candidate-expansion study and separately measured runtimes."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"coarse": "#8a8d93", "fine": "#b96a3b", "regularized": "#216a8c",
          "expanded_top2": "#b13f68", "validation_only": "#579277"}
LABELS = {"coarse": "Fixed coarse", "fine": "All features", "regularized": "Penalty shortlist",
          "expanded_top2": "Top-two shortlist", "validation_only": "Full validation"}
SCENARIOS = ("single_signal", "interaction")
TITLES = {"single_signal": "Single signal", "interaction": "Two-bit interaction"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.png", dpi=180, facecolor="white", bbox_inches="tight")
    fig.savefig(directory / f"{name}.pdf", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_learning(summary, output):
    floor = -0.1 * math.log(0.1) - 0.9 * math.log(0.9)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), sharex=True, sharey=True)
    metrics = (("risk_iid", "Original distribution"), ("risk_shift", "Nuisance-frequency shift"),
               ("risk_worst_group", "Worst nuisance group"))
    for i, scenario in enumerate(SCENARIOS):
        for j, (metric, title) in enumerate(metrics):
            ax = axes[i, j]
            for method in COLORS:
                rows = sorted((r for r in summary if r["scenario"] == scenario and r["method"] == method),
                              key=lambda r: int(r["n_train"]))
                ax.plot([int(r["n_train"]) for r in rows],
                        [float(r[f"{metric}_mean"]) - floor for r in rows], marker="o", ms=4,
                        color=COLORS[method], label=LABELS[method],
                        linestyle="--" if method == "coarse" else "-", lw=1.7)
            ax.set(xscale="log", yscale="log", xticks=[50, 100, 300, 1000, 3000], ylim=(0.00025, 0.55))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.axhline(0.01, color="#b4b8be", ls=":", lw=1)
            ax.grid(alpha=0.16)
            if i == 0:
                ax.set_title(title, fontsize=12)
            if j == 0:
                ax.set_ylabel(f"{TITLES[scenario]}\nMean excess NLL (nats)")
            if i == 1:
                ax.set_xlabel("Training decisions")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("Useful state information improves sample efficiency", fontsize=17, y=0.98)
    fig.text(0.5, 0.012, "30 paired seeds per point; validation size = 100. Exact finite-distribution risks. "
             "Dotted line: predeclared 0.01 target (sample-efficiency rule uses IID risk only).",
             ha="center", fontsize=9, color="#555b65")
    fig.tight_layout(rect=(0, 0.045, 1, 0.89))
    save(fig, output, "learning_and_shift")


def plot_differences(comparisons, output):
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 7.5), sharex=True)
    metrics = (("risk_iid", "Original", "#216a8c"), ("risk_shift", "Shifted", "#b13f68"),
               ("risk_worst_group", "Worst group", "#579277"))
    names = ("expanded_top2_minus_regularized", "expanded_top2_minus_validation_only")
    for i, scenario in enumerate(SCENARIOS):
        for j, comparison in enumerate(names):
            ax = axes[i, j]
            rows = sorted((r for r in comparisons if r["scenario"] == scenario and r["comparison"] == comparison),
                          key=lambda r: int(r["n_train"]))
            for k, (metric, label, color) in enumerate(metrics):
                means = [float(r[f"{metric}_difference_mean"]) for r in rows]
                lower = [m - float(r[f"{metric}_difference_ci95_low"]) for m, r in zip(means, rows)]
                upper = [float(r[f"{metric}_difference_ci95_high"]) - m for m, r in zip(means, rows)]
                ax.errorbar([x + (k-1)*0.17 for x in range(len(rows))], means, yerr=[lower, upper],
                            fmt="o", color=color, label=label, ms=4, capsize=2, lw=1)
            ax.axhline(0, color="#6b7078", lw=0.8)
            ax.set_xticks(range(5), ["50", "100", "300", "1000", "3000"])
            ax.grid(axis="y", alpha=0.16)
            if i == 0:
                ax.set_title("Top two minus " + ("penalty shortlist" if j == 0 else "full validation"))
            if j == 0:
                ax.set_ylabel(f"{TITLES[scenario]}\nPaired risk difference (nats)")
            if i == 1:
                ax.set_xlabel("Training decisions")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.953))
    fig.suptitle("More candidates can increase validation selection error", fontsize=17, y=0.98)
    fig.text(0.5, 0.012, "Below zero favors top two. Pointwise paired bootstrap 95% intervals; "
             "30 seeds, 5,000 resamples; no multiplicity correction.", ha="center", fontsize=9, color="#555b65")
    fig.tight_layout(rect=(0, 0.045, 1, 0.89))
    save(fig, output, "paired_risk_differences")


def plot_runtime(rows, output):
    methods = ("regularized", "expanded_top2", "validation_only")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    for j, validation_size in enumerate((100, 1000)):
        ax = axes[j]
        for i, method in enumerate(methods):
            row = next(r for r in rows if r["n_train"] == "1000" and r["n_features"] == "5"
                       and int(r["n_validation"]) == validation_size and r["method"] == method)
            mid, q1, q3 = (float(row[f"total_ms_{k}"]) for k in ("median", "q1", "q3"))
            ax.bar(i, mid, color=COLORS[method], width=0.6,
                   yerr=[[mid-q1], [q3-mid]], capsize=3, error_kw={"elinewidth": 1})
            ax.text(i, q3+3, f"{mid:.1f}", ha="center", fontsize=10)
        ax.set(xticks=range(3), xticklabels=["Penalty", "Top two", "Full validation"],
               ylim=(0, 160), title=f"5 features; validation = {validation_size}")
        ax.grid(axis="y", alpha=0.16)
        if j == 0:
            ax.set_ylabel("Fit and selection time (ms)")
    ax = axes[2]
    for method in methods:
        selected = sorted((r for r in rows if r["n_train"] == "1000" and r["n_validation"] == "100"
                           and r["method"] == method), key=lambda r: int(r["n_features"]))
        ax.plot([int(r["n_features"]) for r in selected], [float(r["total_ms_median"]) for r in selected],
                color=COLORS[method], marker="o", label=LABELS[method])
    ax.set(title="Exhaustive fitting remains costly", xlabel="Available binary features",
           ylabel="Fit and selection time (ms)", xticks=[2, 3, 4, 5])
    ax.grid(alpha=0.16)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Validation savings leave exhaustive fitting unchanged", fontsize=16, y=0.98)
    fig.text(0.5, 0.01, "Training size = 1,000. One machine, seven measured repeats; bars show median and IQR. "
             "Data generation, diagnostics and prediction excluded.", ha="center", fontsize=9, color="#555b65")
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    save(fig, output, "runtime_tradeoffs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=ROOT / "research/state_regularization/expansion_study")
    parser.add_argument("--runtime-dir", type=Path, default=ROOT / "research/state_regularization/expansion_runtime")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.study_dir / "figures"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    plot_learning(read_csv(args.study_dir / "summary.csv"), output)
    plot_differences(read_csv(args.study_dir / "comparison.csv"), output)
    plot_runtime(read_csv(args.runtime_dir / "runtime_summary.csv"), output)
    print(f"Saved three figures (PNG and PDF) in {output}")


if __name__ == "__main__":
    main()
