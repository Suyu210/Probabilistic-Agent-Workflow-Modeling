"""Display every frozen noise condition, including reversals in method ranking."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def plot_comparison(rows, comparison, output):
    selected = [row for row in rows if row["comparison"] == comparison]
    limit = max(abs(float(row["risk_difference_mean"])) for row in selected)
    limit = max(limit, 1e-6)
    scenarios = ("single_signal", "interaction")
    sample_sizes = sorted({int(row["n_train"]) for row in selected})
    noise = (0.0, 0.1, 0.2)
    fig, axes = plt.subplots(2, len(sample_sizes), figsize=(10, 8), squeeze=False)
    for i, scenario in enumerate(scenarios):
        for j, n_train in enumerate(sample_sizes):
            ax = axes[i, j]
            cells = {(float(row["eta"]), float(row["rho"])): row for row in selected
                     if row["scenario"] == scenario and int(row["n_train"]) == n_train}
            data = np.array([[float(cells[(eta, rho)]["risk_difference_mean"])
                              for rho in noise] for eta in noise])
            heatmap = ax.imshow(data, vmin=-limit, vmax=limit, cmap="RdBu_r", aspect="auto")
            for y, eta in enumerate(noise):
                for x, rho in enumerate(noise):
                    row = cells[(eta, rho)]
                    lo, hi = float(row["risk_difference_ci95_low"]), float(row["risk_difference_ci95_high"])
                    star = " *" if lo > 0 or hi < 0 else ""
                    ax.text(x, y, f"{data[y, x]:+.4f}{star}", ha="center", va="center", fontsize=10,
                            color="white" if abs(data[y, x]) > 0.55 * limit else "#20242a")
            title = "Single signal" if scenario == "single_signal" else "Two-bit interaction"
            ax.set(title=f"{title}; training = {n_train:,}",
                   xticks=range(3), xticklabels=["0%", "10%", "20%"],
                   yticks=range(3), yticklabels=["0%", "10%", "20%"])
            if j == 0:
                ax.set_ylabel("Extra training-label corruption")
            if i == 1:
                ax.set_xlabel("Deployment signal-input corruption")
            for spine in ax.spines.values():
                spine.set_visible(False)
    comparator = "all features" if comparison == "regularized_minus_fine" else "full validation selection"
    fig.suptitle(f"Regularized risk minus {comparator}", fontsize=16, y=0.98)
    fig.subplots_adjust(left=0.10, right=0.83, bottom=0.16, top=0.88, hspace=0.27, wspace=0.18)
    cax = fig.add_axes([0.87, 0.24, 0.025, 0.57])
    fig.colorbar(heatmap, cax=cax, label="Mean paired NLL difference (nats)")
    fig.text(0.5, 0.065, "Blue: regularized risk is lower. Red: regularized risk is higher.",
             ha="center", fontsize=10)
    fig.text(0.5, 0.025, "30 paired seeds per cell; * pointwise 95% interval excludes zero (no multiplicity correction).\n"
             "Validation: 100 original-distribution records; model selection sees no deployment corruption.",
             ha="center", fontsize=9, color="#555b65")
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{comparison}.{extension}", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "research/state_regularization/robustness_study")
    args = parser.parse_args()
    with (args.input_dir / "comparison.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    for comparison in ("regularized_minus_fine", "regularized_minus_validation_only"):
        plot_comparison(rows, comparison, args.input_dir / "figures")
    print(f"Saved two comparison figures (PNG and PDF) in {args.input_dir / 'figures'}")


if __name__ == "__main__":
    main()
