"""Plot a predeclared channel identity without fitting any alignment parameters."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = {"single_signal": ("Single signal", "#216a8c"), "interaction": ("Two-bit interaction", "#b7643c")}
STYLES = {0.1: ":", 0.2: "--", 0.3: "-"}


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot(metrics, invariance, directory):
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.3), sharex=True)
    exposures = sorted({float(r["u"]) for r in metrics})
    for j, n in enumerate((100, 1000)):
        ax = axes[0, j]
        ax.plot(exposures, [2*u for u in exposures], color="#333333", lw=2.5, alpha=0.55,
                label="Theory: slope 2, no fitted scale")
        for scenario, (title, color) in SCENARIOS.items():
            for rho, style in STYLES.items():
                means = [np.mean([float(r["shrinkage"]) for r in metrics
                                  if r["scenario"] == scenario and int(r["n_train"]) == n
                                  and float(r["rho_ref"]) == rho and float(r["u"]) == u]) for u in exposures]
                ax.plot(exposures, means, color=color, linestyle=style, marker="o", ms=3,
                        label=f"{title}; reference {rho:.0%}")
            groups = [[float(r["lambda_range"]) for r in invariance
                       if r["scenario"] == scenario and int(r["n_train"]) == n and float(r["u"]) == u]
                      for u in exposures]
            axes[1, j].plot(exposures, [np.mean(g) for g in groups], "o-", color=color, ms=4, label=f"{title}: mean")
            axes[1, j].plot(exposures, [np.percentile(g, 90) for g in groups], ":", color=color,
                            label=f"{title}: 90th percentile")
        ax.set(title=f"Training records = {n:,}", ylabel=r"Mean calibrated shrinkage $\lambda$")
        axes[1, j].set(xlabel=r"Effective rule-reversal probability $u=\beta\delta$",
                        ylabel=r"Within-fit range of $\lambda$ across channels", xticks=exposures)
        for panel in axes[:, j]:
            panel.grid(alpha=0.16)
            panel.set_ylim(bottom=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.938), frameon=False, fontsize=9)
    axes[1, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Different channels, the same predeclared probability scale", fontsize=16, y=0.987)
    fig.subplots_adjust(top=0.79, bottom=0.13, hspace=0.25, wspace=0.25)
    fig.text(0.5, 0.026, "30 independent fresh seeds; validation size = 100. Beta is calculated as u / delta before observing outcomes.\n"
             "Bottom: compare reference strengths 10%, 20%, 30% within the SAME fitted model and exposure.",
             ha="center", fontsize=9, color="#555b65")
    directory.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"channel_invariance.{suffix}", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "research/state_regularization/mechanism_study")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    plot(read(args.input_dir / "metrics.csv"), read(args.input_dir / "invariance.csv"), args.input_dir / "figures")
    print(f"Saved channel-invariance figure in {args.input_dir / 'figures'}")
