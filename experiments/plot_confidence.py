"""Plot the frozen clean-versus-corrupted tradeoff and matched model controls."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("single_signal", "interaction")
TITLES = {"single_signal": "Single signal", "interaction": "Two-bit interaction"}
COLORS = {"regularized": "#216a8c", "regularized_robust": "#b13f68",
          "fine_robust": "#b96a3b", "validation_robust": "#579277"}
LABELS = {"regularized": "State selection", "regularized_robust": "State + confidence",
          "fine_robust": "All features + confidence", "validation_robust": "Full selection + confidence"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{extension}", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_tradeoff(comparison, mixture_comparison, directory):
    name = "regularized_robust_minus_regularized"
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharey=True)
    for i, scenario in enumerate(SCENARIOS):
        for j, n_train in enumerate((100, 1000)):
            ax = axes[i, j]
            for k, (eta, color) in enumerate(((0.0, "#216a8c"), (0.1, "#b13f68"), (0.2, "#579277"))):
                rows = [r for r in comparison if r["comparison"] == name and r["scenario"] == scenario
                        and int(r["n_train"]) == n_train and float(r["eta"]) == eta]
                rows.sort(key=lambda r: float(r["rho"]))
                mix = next(r for r in mixture_comparison if r["comparison"] == name and r["scenario"] == scenario
                           and int(r["n_train"]) == n_train and float(r["eta"]) == eta)
                values = [(r, "risk") for r in rows] + [(mix, "mixture_risk")]
                means = [float(r[f"{field}_difference_mean"]) for r, field in values]
                lower = [value - float(r[f"{field}_difference_ci95_low"])
                         for value, (r, field) in zip(means, values)]
                upper = [float(r[f"{field}_difference_ci95_high"]) - value
                         for value, (r, field) in zip(means, values)]
                ax.errorbar([x + (k-1)*0.18 for x in range(4)], means, yerr=[lower, upper],
                            fmt="o", capsize=3, ms=4, lw=1, color=color, label=f"{eta:.0%} extra label error")
            ax.axhline(0, color="#707680", lw=1)
            ax.set(title=f"{TITLES[scenario]}; training = {n_train:,}",
                   xticks=range(4), xticklabels=["Clean", "10% input\nerror", "20% input\nerror", "50/50 mix"])
            ax.grid(axis="y", alpha=0.15)
            if j == 0:
                ax.set_ylabel("NLL change from state selection alone")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.937), ncol=3, frameon=False)
    fig.suptitle("The measured price of clean precision and gain in robustness", fontsize=16, y=0.99)
    fig.subplots_adjust(top=0.82, bottom=0.12, hspace=0.30, wspace=0.12)
    fig.text(0.5, 0.025, "Below zero favors confidence regularization. 30 paired seeds; pointwise 95% bootstrap intervals.\n"
             "A single predictor and shrinkage coefficient are frozen across every deployment condition.",
             ha="center", fontsize=9, color="#555b65")
    save(fig, directory, "confidence_tradeoff")


def plot_mixture(summary, directory):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharey="row")
    for i, scenario in enumerate(SCENARIOS):
        mixture_flip = 0.18 if scenario == "single_signal" else 0.228
        floor = -mixture_flip*math.log(mixture_flip) - (1-mixture_flip)*math.log(1-mixture_flip)
        for j, n_train in enumerate((100, 1000)):
            ax = axes[i, j]
            for method, color in COLORS.items():
                rows = sorted((r for r in summary if r["scenario"] == scenario
                               and int(r["n_train"]) == n_train and r["method"] == method),
                              key=lambda r: float(r["eta"]))
                ax.plot([100*float(r["eta"]) for r in rows], [float(r["mixture_risk_mean"]) for r in rows],
                        color=color, marker="o", label=LABELS[method], ms=4,
                        linestyle="--" if method == "regularized" else "-")
            ax.axhline(floor, color="#a1a6ae", ls=":", lw=1)
            ax.set(title=f"{TITLES[scenario]}; training = {n_train:,}", xticks=[0, 10, 20])
            ax.grid(alpha=0.15)
            if j == 0:
                ax.set_ylabel("Mean fixed-mixture NLL (nats)")
            if i == 1:
                ax.set_xlabel("Extra training-label error (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.937), ncol=2, frameon=False)
    fig.suptitle("State selection and confidence shrinkage contribute together", fontsize=16, y=0.995)
    fig.subplots_adjust(top=0.80, bottom=0.14, hspace=0.30, wspace=0.12)
    fig.text(0.5, 0.025, "Fixed objective: 50% clean + 50% reference input-error risk (20%). 30 seeds per point.\n"
             "Dotted line: Bayes risk of the mixture for a single predictor. Validation budget = 100 for every method.",
             ha="center", fontsize=9, color="#555b65")
    save(fig, directory, "confidence_mixture")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "research/state_regularization/confidence_study")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    plot_tradeoff(read_csv(args.input_dir / "comparison.csv"), read_csv(args.input_dir / "mixture_comparison.csv"),
                  args.input_dir / "figures")
    plot_mixture(read_csv(args.input_dir / "mixture_summary.csv"), args.input_dir / "figures")
    print(f"Saved two confidence figures in {args.input_dir / 'figures'}")


if __name__ == "__main__":
    main()
