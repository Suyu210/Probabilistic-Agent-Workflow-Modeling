"""Frozen robustness study with paired label and deployment corruption.

All selection uses a separately sampled, cleanly recorded validation subset.
Deployment input corruption is evaluated exactly after selection; its risks
never affect fitting, feature selection or penalty choice. Cached candidate
fits and validation scores are for batch analysis, not runtime evidence.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from .candidate_expansion import fit_training_candidates
from .expansion_experiment import METHODS, freeze_selections
from .regularization_experiment import (
    COEFFICIENTS, DOMAINS, FEATURE_NAMES, LABELS, SCENARIOS, generate_examples,
)
from .robustness_evaluation import corrupt_training_labels, exact_corrupted_risk


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "research/state_regularization/robustness_protocol.json"
PRIMARY_COMPARATORS = ("fine", "validation_only")
CELL_FIELDS = ("scenario", "n_train", "eta", "rho")
SUMMARY_FIELDS = ("risk", "excess_risk", "bayes_risk", "train_degradation", "input_degradation",
                  "complexity", "observed_states", "shortlist_size", "validation_nll",
                  "essential_retained", "exact_feature_recovery")
PAIRED_FIELDS = ("risk", "excess_risk", "train_degradation", "input_degradation", "complexity",
                 "essential_retained", "exact_feature_recovery")


def _validate_protocol(protocol):
    for field in ("sample_sizes", "seeds"):
        values = protocol[field]
        minimum = 0 if field == "seeds" else 1
        if not values or len(set(values)) != len(values) or any(
                type(value) is not int or value < minimum for value in values):
            raise ValueError(f"{field} must contain distinct integers >= {minimum}")
    scenarios = protocol["scenarios"]
    if not scenarios or len(set(scenarios)) != len(scenarios) or any(s not in SCENARIOS for s in scenarios):
        raise ValueError("scenarios must be nonempty, unique and supported")
    if type(protocol["validation_size"]) is not int or protocol["validation_size"] < 1:
        raise ValueError("validation_size must be a positive integer")
    for field in ("training_label_corruption", "deployment_signal_corruption"):
        values = protocol[field]
        if (not values or len(set(values)) != len(values) or 0.0 not in values
                or any(value not in (0.0, 0.1, 0.2) for value in values)):
            raise ValueError(f"{field} must include baseline zero and distinct frozen corruption levels")
    if (protocol["alpha"] != 1.0 or protocol["base_flip_probability"] != 0.1
            or protocol["top_k"] != 2 or tuple(protocol["coefficient_grid"]) != COEFFICIENTS
            or tuple(protocol["methods"]) != METHODS or protocol["primary_method"] != "regularized"
            or tuple(protocol["primary_comparators"]) != PRIMARY_COMPARATORS
            or protocol["comparisons"] != [f"regularized_minus_{m}" for m in PRIMARY_COMPARATORS]):
        raise ValueError("Model specification must match the frozen robustness study")
    bootstrap = protocol["bootstrap"]
    if type(bootstrap["resamples"]) is not int or bootstrap["resamples"] < 1:
        raise ValueError("bootstrap resamples must be a positive integer")
    if type(bootstrap["seed"]) is not int or bootstrap["seed"] < 0:
        raise ValueError("bootstrap seed must be a nonnegative integer")


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _moments(rows, fields):
    result = {}
    for field in fields:
        values = [row[field] for row in rows]
        result[field + "_mean"] = statistics.mean(values)
        result[field + "_sd"] = statistics.stdev(values) if len(values) > 1 else ""
    return result


def add_paired_degradations(metrics):
    """Attach degradation relative to the matching clean condition, not a pool."""
    key_fields = ("scenario", "n_train", "seed", "method", "eta", "rho")
    index = {tuple(row[field] for field in key_fields): row for row in metrics}
    if len(index) != len(metrics):
        raise ValueError("Each scenario/size/seed/method/corruption combination must be unique")
    result = []
    for row in metrics:
        prefix = tuple(row[field] for field in key_fields[:4])
        train_baseline = index[prefix + (0.0, row["rho"])]
        input_baseline = index[prefix + (row["eta"], 0.0)]
        result.append(dict(row, train_degradation=row["risk"] - train_baseline["risk"],
                           input_degradation=row["risk"] - input_baseline["risk"]))
    return result


def summarize_results(metrics, protocol):
    """Describe seed variation and compare paired methods within each cell."""
    groups = defaultdict(list)
    for row in metrics:
        groups[tuple(row[field] for field in (*CELL_FIELDS, "method"))].append(row)
    summary = [dict(zip((*CELL_FIELDS, "method"), key), n_replicates=len(rows),
                    **_moments(rows, SUMMARY_FIELDS),
                    risk_p90=float(np.percentile([row["risk"] for row in rows], 90)))
               for key, rows in sorted(groups.items())]
    index = {tuple(row[field] for field in (*CELL_FIELDS, "seed", "method")): row for row in metrics}
    paired = []
    for key, regularized in sorted(index.items()):
        if key[-1] != "regularized":
            continue
        for comparator in PRIMARY_COMPARATORS:
            other = index[key[:-1] + (comparator,)]
            if regularized["bayes_risk"] != other["bayes_risk"]:
                raise ArithmeticError("Paired methods must be evaluated against the same Bayes risk")
            paired.append(dict(zip((*CELL_FIELDS, "seed"), key[:-1]),
                comparison=f"regularized_minus_{comparator}",
                **{field + "_difference": regularized[field] - other[field] for field in PAIRED_FIELDS}))
    paired_groups = defaultdict(list)
    for row in paired:
        paired_groups[tuple(row[field] for field in (*CELL_FIELDS, "comparison"))].append(row)
    difference_fields = tuple(field + "_difference" for field in PAIRED_FIELDS)
    comparison = []
    for key, rows in sorted(paired_groups.items()):
        digest = hashlib.sha256(f"{protocol['bootstrap']['seed']}|{key}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest, "big"))
        indices = rng.integers(len(rows), size=(protocol["bootstrap"]["resamples"], len(rows)))
        entry = dict(zip((*CELL_FIELDS, "comparison"), key), n_replicates=len(rows),
                     **_moments(rows, difference_fields))
        for field in difference_fields:
            values = np.array([row[field] for row in rows])
            low, high = np.percentile(values[indices].mean(axis=1), [2.5, 97.5])
            entry.update({field + "_ci95_low": float(low), field + "_ci95_high": float(high)})
        comparison.append(entry)
    return summary, paired, comparison


def run_study(output_dir: str | Path, protocol: dict | None = None) -> dict:
    """Run the predeclared matrix; tiny protocol copies support local tests."""
    if protocol is None:
        protocol = json.loads(DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    protocol = json.loads(json.dumps(protocol))
    _validate_protocol(protocol)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = ("src/pawm/models.py", "src/pawm/schema.py", "src/pawm/state_regularization.py",
               "src/pawm/candidate_expansion.py", "src/pawm/regularization_experiment.py",
               "src/pawm/selection_validation.py", "src/pawm/expansion_experiment.py",
               "src/pawm/robustness_evaluation.py", "src/pawm/robustness_experiment.py",
               "experiments/run_robustness.py")
    fit_count = math.prod(len(protocol[field]) for field in
                         ("scenarios", "sample_sizes", "seeds", "training_label_corruption"))
    metadata = dict(
        fitted_condition_count=fit_count,
        evaluated_condition_count=fit_count * len(protocol["deployment_signal_corruption"]),
        metrics_row_count=fit_count * len(protocol["deployment_signal_corruption"]) * len(METHODS),
        python_version=platform.python_version(), numpy_version=np.__version__,
        source_hash_normalization="UTF-8 source text with CRLF and CR normalized to LF",
        source_sha256={name: hashlib.sha256((ROOT / name).read_text(encoding="utf-8")
                       .replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")).hexdigest()
                       for name in sources},
        primary_method="regularized", primary_comparators=list(PRIMARY_COMPARATORS),
        data_streams=["robustness_train", "robustness_validation"],
        selection_boundary="All five models frozen before any deployment risk; identical models across rho",
        validation_assumption="Independent cleanly recorded validation with only the original base outcome noise",
        population_boundary="Exact analytic expected loss; no population quantity is used for selection",
        interval_scope="Pointwise paired-seed percentile intervals, no multiple-comparison adjustment",
        stability_scope="Descriptive risk SD/p90 and feature recovery; not uniform algorithmic stability",
        runtime_boundary="Shared fitted banks and validation scores; this runner is not runtime evidence",
    )
    for name, content in (("protocol", protocol), ("metadata", metadata)):
        (output_dir / f"{name}.json").write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    raw_metrics = []
    for scenario in protocol["scenarios"]:
        essential = {FEATURE_NAMES[0]} if scenario == "single_signal" else set(FEATURE_NAMES[:2])
        for seed in protocol["seeds"]:
            full_train = generate_examples(scenario, max(protocol["sample_sizes"]), seed,
                                           "robustness_train", protocol["base_flip_probability"])
            validation = generate_examples(scenario, protocol["validation_size"], seed,
                                           "robustness_validation", protocol["base_flip_probability"])
            for eta in protocol["training_label_corruption"]:
                corrupted_train = corrupt_training_labels(full_train, scenario, seed, eta)
                for n_train in protocol["sample_sizes"]:
                    candidates = fit_training_candidates(corrupted_train[:n_train], FEATURE_NAMES,
                                                         DOMAINS, LABELS, alpha=protocol["alpha"])
                    selections, shortlists = freeze_selections(candidates, validation,
                        protocol["coefficient_grid"], n_train, protocol["top_k"])
                    # Freeze once per eta, n and seed. Rho never enters any selector.
                    for rho in protocol["deployment_signal_corruption"]:
                        risks = {method: exact_corrupted_risk(selected.model, scenario, rho,
                                                             protocol["base_flip_probability"])
                                 for method, selected in selections.items()}
                        for method in METHODS:
                            selected = selections[method]
                            raw_metrics.append(dict(scenario=scenario, n_train=n_train, seed=seed,
                                eta=eta, rho=rho, method=method, features="|".join(selected.features),
                                complexity=selected.complexity,
                                observed_states=len(selected.model.counts_by_state),
                                shortlist_size=len(shortlists[method]) if method in shortlists else 1,
                                essential_retained=int(essential.issubset(selected.features)),
                                exact_feature_recovery=int(essential == set(selected.features)),
                                validation_nll=selected.validation_nll, **risks[method]))
    metrics = add_paired_degradations(raw_metrics)
    summary, paired, comparison = summarize_results(metrics, protocol)
    for name, rows in (("metrics", metrics), ("summary", summary),
                       ("paired_differences", paired), ("comparison", comparison)):
        _write_csv(output_dir / f"{name}.csv", rows)
    return metadata
