"""Show the confidence path and the cost of a mismatched environment preference."""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BETAS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
SCENARIOS = ("single_signal", "interaction")
TITLES = ("Single signal", "Two-bit interaction")
COLORS = {100: "#b7643c", 1000: "#216a8c"}


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def cross_entropy(p, t):
    return -p * np.log(t) - (1 - p) * np.log(1 - t)


def plot_path(summary, directory):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2))
    for i, (scenario, title) in enumerate(zip(SCENARIOS, TITLES)):
        delta = 0.2 if i == 0 else 0.32
        beta = np.linspace(0, 1, 151)
        t = 0.1 + 0.8 * beta * delta
        axes[i, 0].plot(beta, 2 * beta * delta, "--", color="#555b65", label="Ideal clean base")
        axes[i, 1].plot(cross_entropy(0.1, t), cross_entropy(0.1 + 0.8 * delta, t),
                        "--", color="#555b65", label="Ideal clean base")
        for n, color in COLORS.items():
            index = {r["method"]: r for r in summary if r["scenario"] == scenario
                     and int(r["n_train"]) == n and float(r["eta"]) == 0}
            rows = [index[f"beta_{b:g}"] for b in BETAS]
            axes[i, 0].plot(BETAS, [float(r["shrinkage_mean"]) for r in rows], "o-",
                            color=color, ms=4, label=f"{n:,} training records")
            x = [float(r["risk_clean_mean"]) for r in rows]
            y = [float(r["risk_reference_mean"]) for r in rows]
            axes[i, 1].plot(x, y, "o-", color=color, ms=4)
            if n == 1000:
                for b, xv, yv in zip(BETAS, x, y):
                    axes[i, 1].annotate(f"{b:g}", (xv, yv), xytext=(5, 5), textcoords="offset points", fontsize=8)
            budget = index["budget"]
            axes[i, 1].scatter(float(budget["risk_clean_mean"]), float(budget["risk_reference_mean"]),
                               color=color, marker="*", s=130, edgecolors="white", zorder=5)
        axes[i, 0].set(title=f"{title}: confidence strength", xlabel=r"Calibration preference $\beta$",
                       ylabel=r"Mean shrinkage $\lambda$", xticks=BETAS)
        axes[i, 1].set(title=f"{title}: clean / perturbed trade-off", xlabel="Clean NLL (lower is better)",
                       ylabel="20% input-error NLL (lower is better)")
        for ax in axes[i]:
            ax.grid(alpha=0.16)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.94), frameon=False)
    fig.suptitle("One coefficient traces a controllable clean-robust path", y=0.985, fontsize=16)
    fig.subplots_adjust(top=0.85, bottom=0.14, hspace=0.43, wspace=0.28)
    fig.text(0.5, 0.025, "30 fresh seeds per point; no extra training-label corruption. Numbers on right: calibration preference beta.\n"
             "Stars: data-selected 0.01 validation-budget rule. Reference input error = 20%; validation records = 100.",
             ha="center", fontsize=9, color="#555b65")
    save(fig, directory, "confidence_path")


def plot_mismatch(summary, directory):
    methods = [f"beta_{b:g}" for b in BETAS] + ["budget"]
    gammas = (0.0, 0.25, 0.5, 0.75, 1.0)
    data = []
    for scenario in SCENARIOS:
        index = {(r["method"], float(r["gamma"])): float(r["excess_risk_mean"])
                 for r in summary if r["scenario"] == scenario and int(r["n_train"]) == 1000 and float(r["eta"]) == 0}
        data.append(np.array([[index[m, g] for m in methods] for g in gammas]))
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.4))
    vmax = max(float(a.max()) for a in data)
    for ax, values, title in zip(axes, data, TITLES):
        im = ax.imshow(values, cmap="YlOrRd", vmin=0, vmax=vmax, aspect="auto")
        for i in range(len(gammas)):
            for j in range(len(methods)):
                ax.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center", fontsize=9,
                        color="white" if values[i, j] > vmax * 0.6 else "#242424")
        ax.set(title=title, xticks=range(len(methods)), xticklabels=[f"{b:g}" for b in BETAS] + ["Budget"],
               yticks=range(len(gammas)), yticklabels=[f"{g:g}" for g in gammas],
               xlabel=r"Calibration preference $\beta$ / budget rule",
               ylabel=r"Actual perturbed-environment fraction $\gamma$")
    fig.subplots_adjust(top=0.80, bottom=0.23, right=0.90, wspace=0.28)
    cax = fig.add_axes([0.92, 0.23, 0.014, 0.57])
    fig.colorbar(im, cax=cax, label="Mixture excess NLL")
    fig.suptitle("Calibration preference and actual environment need not match", fontsize=16, y=0.96)
    fig.text(0.5, 0.045, "1,000 training records, 100 validation records, 30 seeds; no extra training-label corruption.\n"
             "Each row compares the SAME actual mixture. Floor: Bayes risk when environment identity is unobserved.",
             ha="center", fontsize=9, color="#555b65")
    save(fig, directory, "environment_mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "research/state_regularization/tradeoff_study")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    plot_path(read(args.input_dir / "summary.csv"), args.input_dir / "figures")
    plot_mismatch(read(args.input_dir / "mixture_summary.csv"), args.input_dir / "figures")
    print(f"Saved two figures in {args.input_dir / 'figures'}")
