"""Plot the fixed state-complexity pilot from saved CSV measurements."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SCENARIOS = {"single_signal": "One relevant feature", "interaction": "Two-feature XOR"}
METHODS = {
    "coarse": ("Coarse", "#637381", "o", "--"),
    "fine": ("Fine", "#c65b32", "s", "-"),
    "regularized": ("Regularized", "#146f83", "o", "-"),
    "validation_only": ("Validation only", "#8354a0", "x", ":"),
}
ENTROPY = -0.1 * math.log(0.1) - 0.9 * math.log(0.9)


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def curve(ax, groups, xs, metric, *, label, color, marker="o", linestyle="-", band=True):
    values = [[float(row[metric]) for row in rows] for rows in groups]
    centers = [mean(group) for group in values]
    spreads = [stdev(group) if len(group) > 1 else 0 for group in values]
    ax.plot(xs, centers, label=label, color=color, marker=marker, linestyle=linestyle,
            linewidth=1.8, markersize=5)
    if band:
        ax.fill_between(xs, [m - s for m, s in zip(centers, spreads)],
                        [m + s for m, s in zip(centers, spreads)], color=color, alpha=0.09)


def panels(title: str):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5), layout="constrained")
    fig.suptitle(title, fontsize=14, fontweight="bold")
    for ax, scenario in zip(axes, SCENARIOS):
        ax.set_title(SCENARIOS[scenario], fontsize=11)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    return fig, axes


def save(fig, directory: Path, stem: str):
    for extension in ("png", "pdf"):
        fig.savefig(directory / f"{stem}.{extension}", dpi=180)
    plt.close(fig)


def plot_pilot(directory: Path) -> None:
    measurements = read_rows(directory / "metrics.csv")
    candidates = read_rows(directory / "candidate_metrics.csv")
    paths = read_rows(directory / "penalty_path.csv")
    figures = directory / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10})

    fig, axes = panels("Predictive loss with three added irrelevant features")
    for ax, scenario in zip(axes, SCENARIOS):
        rows = [r for r in measurements if r["scenario"] == scenario and r["noise_bits"] == "3"]
        sizes = sorted({int(r["n_train"]) for r in rows})
        for method, (label, color, marker, linestyle) in METHODS.items():
            groups = [[r for r in rows if int(r["n_train"]) == n and r["method"] == method] for n in sizes]
            curve(ax, groups, sizes, "test_nll", label=label, color=color, marker=marker, linestyle=linestyle)
        ax.axhline(ENTROPY, color="#222222", alpha=0.5, linewidth=1, linestyle=":", label="Population optimum")
        ax.set_xscale("log")
        ax.set_xticks(sizes, [str(n) for n in sizes])
        ax.set_xlabel("Training decisions")
        ax.set_ylabel("Test NLL (nats; lower is better)")
        ax.legend(fontsize=8, loc="best")
    fig.supxlabel("Means and shaded ±1 sample SD across five seeds; pilot evidence", fontsize=9)
    save(fig, figures, "learning_curves")

    fig, axes = panels("State complexity trades information against estimation error")
    for ax, scenario in zip(axes, SCENARIOS):
        rows = [r for r in candidates if r["scenario"] == scenario and r["noise_bits"] == "3" and r["n_train"] == "100"]
        sizes = sorted({int(r["complexity"]) for r in rows})
        seeds = sorted({r["seed"] for r in rows})
        # Pick within each size by TRAIN loss only; test values are descriptive.
        groups = [[min((r for r in rows if int(r["complexity"]) == size and r["seed"] == seed),
                       key=lambda r: (float(r["train_nll"]), r["features"])) for seed in seeds] for size in sizes]
        curve(ax, groups, sizes, "train_nll", label="Training loss", color="#637381", linestyle="--")
        curve(ax, groups, sizes, "test_nll", label="Test loss", color="#146f83")
        ax.axhline(ENTROPY, color="#222222", alpha=0.5, linewidth=1, linestyle=":", label="Population optimum")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes, [str(n) for n in sizes])
        ax.set_xlabel("Parameters / possible binary-action states")
        ax.set_ylabel("NLL (nats)")
        ax.legend(fontsize=8, loc="best")
    fig.supxlabel("100 training decisions; best training fit at each size; means ±1 SD over five seeds", fontsize=9)
    save(fig, figures, "complexity_tradeoff")

    fig, axes = panels("Increasing the complexity penalty removes state distinctions")
    for ax, scenario in zip(axes, SCENARIOS):
        rows = [r for r in paths if r["scenario"] == scenario and r["noise_bits"] == "3"]
        sizes = sorted({int(r["n_train"]) for r in rows})
        coefficients = sorted({float(r["coefficient"]) for r in rows})
        for n, color in zip(sizes, ("#c65b32", "#637381", "#146f83")):
            groups = [[r for r in rows if int(r["n_train"]) == n and float(r["coefficient"]) == c] for c in coefficients]
            curve(ax, groups, coefficients, "complexity", label=f"n = {n:,}", color=color, band=False)
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_xticks((0, 0.1, 1, 10, 100), ("0", "0.1", "1", "10", "100"))
        ax.set_yscale("log", base=2)
        ax.set_yticks((1, 2, 4, 8, 16, 32), ("1", "2", "4", "8", "16", "32"))
        ax.set_xlabel("Coefficient c in training NLL + cC/n")
        ax.set_ylabel("Mean selected parameter count")
        ax.legend(fontsize=8)
    fig.supxlabel("Training-only penalty path; coefficient choice for the reported method uses validation", fontsize=9)
    save(fig, figures, "penalty_path")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/state_regularization"))
    args = parser.parse_args()
    plot_pilot(args.input_dir)
    print(f"Saved three PNG/PDF figures in {args.input_dir / 'figures'}")
