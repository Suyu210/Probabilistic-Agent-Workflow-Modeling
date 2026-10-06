"""Frozen study of candidate expansion, covariate shift and sample efficiency.

The batch study shares fitted candidates and cached validation losses across
methods. It is not a runtime implementation: the separate timing study scores
only the candidates each method actually needs. Population risks are revealed
only after all five selections are frozen.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import statistics
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from .candidate_expansion import fit_training_candidates, penalty_shortlist, score_validation
from .regularization_experiment import (
    COEFFICIENTS, DOMAINS, FEATURE_NAMES, LABELS, SCENARIOS, generate_examples,
)
from .selection_validation import population_examples
from .state_regularization import choose_validation


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "research/state_regularization/expansion_protocol.json"
METHODS = ("coarse", "fine", "regularized", "expanded_top2", "validation_only")
SELECTORS = ("regularized", "expanded_top2", "validation_only")
RISK_FIELDS = ("risk_iid", "risk_shift", "risk_worst_group")
SHIFT_PROBABILITY = 0.8


def binary_entropy(probability: float) -> float:
    if not 0 <= probability <= 1:
        raise ValueError("probability must lie in [0, 1]")
    return -math.fsum(p * math.log(p) for p in (probability, 1 - probability) if p)


def nuisance_group_weights(shift_probability: float = SHIFT_PROBABILITY) -> dict:
    """Exact masses of z1,z2,z3; bit order is FEATURE_NAMES[2:]."""
    if not 0 <= shift_probability <= 1:
        raise ValueError("shift_probability must lie in [0, 1]")
    return {bits: math.prod(shift_probability if bit else 1 - shift_probability
                            for bit in bits)
            for bits in product((0, 1), repeat=3)}


def exact_risks(model, scenario: str, flip_probability: float = 0.1,
                shift_probability: float = SHIFT_PROBABILITY) -> dict[str, float]:
    """Exact log risks on 32 contexts, both actions, and eight nuisance groups.

    Signal bits remain independent and uniform in every distribution. The
    conditional action mechanism is identical under IID and shifted contexts.
    """
    weights = nuisance_group_weights(shift_probability)
    losses = defaultdict(list)
    for example, p1 in population_examples(scenario, flip_probability):
        group = tuple(DOMAINS[field].index(getattr(example.state, field))
                      for field in FEATURE_NAMES[2:])
        probabilities = model.predict_proba(example)
        losses[group].append(-math.fsum(
            p * math.log(probabilities[label])
            for label, p in zip(LABELS, (1 - p1, p1)) if p))
    group_risks = {group: math.fsum(values) / len(values) for group, values in losses.items()}
    return dict(risk_iid=math.fsum(group_risks.values()) / len(group_risks),
                risk_shift=math.fsum(weights[group] * value for group, value in group_risks.items()),
                risk_worst_group=max(group_risks.values()))


def freeze_selections(candidates, validation, coefficients, n_train, top_k=2):
    """Construct training-only shortlists, then freeze all held-out choices.

    Cached full-bank validation scores are a batch-study convenience. Neither
    shortlist construction nor any selector accepts population information.
    """
    training_shortlists = {
        "regularized": penalty_shortlist(candidates, coefficients, n_train, top_k=1),
        "expanded_top2": penalty_shortlist(candidates, coefficients, n_train, top_k=top_k),
        "validation_only": candidates,
    }
    scored = score_validation(candidates, validation)
    by_features = {candidate.features: candidate for candidate in scored}
    shortlists = {method: tuple(by_features[item.features] for item in shortlist)
                  for method, shortlist in training_shortlists.items()}
    selections = {
        "coarse": by_features[(FEATURE_NAMES[0],)],
        "fine": by_features[tuple(sorted(FEATURE_NAMES))],
        **{method: choose_validation(shortlists[method]) for method in SELECTORS},
    }
    return selections, shortlists


def selection_diagnostics(selections, shortlists, risks):
    """IID oracle quantities diagnose frozen choices; they never select models."""
    full_best = min(value["risk_iid"] for value in risks.values())
    result = {}
    for method in SELECTORS:
        shortlist_best = min(risks[item.features]["risk_iid"] for item in shortlists[method])
        restriction = shortlist_best - full_best
        regret = risks[selections[method].features]["risk_iid"] - shortlist_best
        if min(restriction, regret) < -1e-12:
            raise ArithmeticError("Oracle risk must not exceed a selected candidate risk")
        result[method] = dict(full_oracle_risk=full_best, shortlist_oracle_risk=shortlist_best,
                              restriction_cost=restriction, selection_regret=regret)
    if result["expanded_top2"]["restriction_cost"] > result["regularized"]["restriction_cost"] + 1e-12:
        raise ArithmeticError("Expanding a nested shortlist cannot increase restriction cost")
    return result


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
    if (protocol["alpha"] != 1.0 or protocol["flip_probability"] != 0.1
            or protocol["top_k"] != 2 or tuple(protocol["coefficient_grid"]) != COEFFICIENTS
            or tuple(protocol["methods"]) != METHODS):
        raise ValueError("Model specification must match the frozen study")
    bootstrap = protocol["bootstrap"]
    if type(bootstrap["resamples"]) is not int or bootstrap["resamples"] < 1:
        raise ValueError("bootstrap resamples must be a positive integer")
    if type(bootstrap["seed"]) is not int or bootstrap["seed"] < 0:
        raise ValueError("bootstrap seed must be a nonnegative integer")
    threshold = protocol["sample_efficiency"]["excess_nll_threshold"]
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("sample-efficiency threshold must be finite and nonnegative")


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


def summarize_sample_efficiency(summary, threshold=0.01, flip_probability=0.1):
    """Descriptive first persistent threshold crossing on the tested size grid."""
    groups = defaultdict(list)
    for row in summary:
        groups[(row["scenario"], row["method"])].append(row)
    floor = binary_entropy(flip_probability)
    result = []
    for (scenario, method), rows in sorted(groups.items()):
        ordered = sorted(rows, key=lambda row: row["n_train"])
        qualifying = [index for index in range(len(ordered))
                      if all(row["risk_iid_mean"] - floor <= threshold for row in ordered[index:])]
        first_n = ordered[qualifying[0]]["n_train"] if qualifying else ""
        result.append(dict(scenario=scenario, method=method, excess_nll_threshold=threshold,
                           population_risk_floor=floor, first_persistent_n_train=first_n,
                           status="reached" if qualifying else "not_reached",
                           max_tested_n_train=ordered[-1]["n_train"],
                           interpretation="descriptive finite-grid sample efficiency; not optimization time"))
    return result


def _summarize(metrics, diagnostics, protocol):
    groups = defaultdict(list)
    for row in metrics:
        groups[(row["scenario"], row["n_train"], row["method"])].append(row)
    fields = (*RISK_FIELDS, "validation_nll", "complexity", "observed_states", "shortlist_size",
              "essential_retained", "exact_feature_recovery")
    summary = [dict(zip(("scenario", "n_train", "method"), key), n_replicates=len(rows),
                    **_moments(rows, fields)) for key, rows in sorted(groups.items())]
    metric_index = {(row["scenario"], row["n_train"], row["seed"], row["method"]): row for row in metrics}
    diagnostic_index = {(row["scenario"], row["n_train"], row["seed"], row["method"]): row
                        for row in diagnostics}
    paired = []
    for key, expanded in sorted(metric_index.items()):
        scenario, n_train, seed, method = key
        if method != "expanded_top2":
            continue
        for comparator in ("regularized", "validation_only"):
            other_key = (scenario, n_train, seed, comparator)
            other = metric_index[other_key]
            differences = {field + "_difference": expanded[field] - other[field]
                           for field in (*RISK_FIELDS, "complexity", "shortlist_size")}
            differences.update({field + "_difference": diagnostic_index[key][field]
                                - diagnostic_index[other_key][field]
                                for field in ("restriction_cost", "selection_regret")})
            paired.append(dict(scenario=scenario, n_train=n_train, seed=seed,
                               comparison=f"expanded_top2_minus_{comparator}", **differences))
    paired_groups = defaultdict(list)
    for row in paired:
        paired_groups[(row["scenario"], row["n_train"], row["comparison"])].append(row)
    comparison = []
    difference_fields = (*[field + "_difference" for field in RISK_FIELDS],
                         "complexity_difference", "shortlist_size_difference",
                         "restriction_cost_difference", "selection_regret_difference")
    for key, rows in sorted(paired_groups.items()):
        # Stable per-cell streams prevent unrelated cells changing an interval.
        digest = hashlib.sha256(f"{protocol['bootstrap']['seed']}|{key}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest, "big"))
        indices = rng.integers(len(rows), size=(protocol["bootstrap"]["resamples"], len(rows)))
        entry = dict(zip(("scenario", "n_train", "comparison"), key), n_replicates=len(rows),
                     **_moments(rows, difference_fields))
        for field in difference_fields:
            values = np.array([row[field] for row in rows])
            low, high = np.percentile(values[indices].mean(axis=1), [2.5, 97.5])
            entry.update({field + "_ci95_low": float(low), field + "_ci95_high": float(high)})
        comparison.append(entry)
    efficiency = summarize_sample_efficiency(summary,
        protocol["sample_efficiency"]["excess_nll_threshold"], protocol["flip_probability"])
    return summary, comparison, paired, efficiency


def run_study(output_dir: str | Path, protocol: dict | None = None) -> dict:
    """Run the frozen design; smaller protocol copies are reserved for tests."""
    if protocol is None:
        protocol = json.loads(DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    protocol = json.loads(json.dumps(protocol))
    _validate_protocol(protocol)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = ("src/pawm/state_regularization.py", "src/pawm/candidate_expansion.py",
               "src/pawm/regularization_experiment.py", "src/pawm/selection_validation.py",
               "src/pawm/expansion_experiment.py", "experiments/run_candidate_expansion.py")
    metadata = dict(
        condition_count=math.prod(len(protocol[field]) for field in ("scenarios", "sample_sizes", "seeds")),
        python_version=platform.python_version(), numpy_version=np.__version__,
        source_hash_normalization="UTF-8 source text with CRLF and CR normalized to LF",
        source_sha256={name: hashlib.sha256((ROOT / name).read_text(encoding="utf-8")
                       .replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")).hexdigest()
                       for name in sources},
        feature_mapping=dict(zip(FEATURE_NAMES, ("x1", "x2", "z1", "z2", "z3"))),
        covariate_shift_probability=SHIFT_PROBABILITY,
        shifted_to_iid_density_ratio_upper_bound=(2 * SHIFT_PROBABILITY) ** 3,
        population_risk_floor=binary_entropy(protocol["flip_probability"]),
        selection_boundary="All five choices frozen before any population risk is evaluated",
        validation_cache="Full-bank losses shared only in this statistical batch runner; not runtime evidence",
        interval_scope="Pointwise paired-seed bootstrap intervals; no multiple-comparison adjustment",
        sample_efficiency_scope="Finite-grid mean excess risk crossing, not asymptotic or optimizer convergence",
    )
    for name, content in (("protocol", protocol), ("metadata", metadata)):
        (output_dir / f"{name}.json").write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    metrics, diagnostics = [], []
    for scenario in protocol["scenarios"]:
        essential = {FEATURE_NAMES[0]} if scenario == "single_signal" else set(FEATURE_NAMES[:2])
        for seed in protocol["seeds"]:
            full_train = generate_examples(scenario, max(protocol["sample_sizes"]), seed, "train",
                                           protocol["flip_probability"])
            validation = generate_examples(scenario, protocol["validation_size"], seed, "validation",
                                           protocol["flip_probability"])
            for n_train in protocol["sample_sizes"]:
                candidates = fit_training_candidates(full_train[:n_train], FEATURE_NAMES, DOMAINS, LABELS,
                                                     alpha=protocol["alpha"])
                selections, shortlists = freeze_selections(candidates, validation,
                    protocol["coefficient_grid"], n_train, protocol["top_k"])
                # All choices are immutable before population truth is inspected.
                risks = {item.features: exact_risks(item.model, scenario, protocol["flip_probability"])
                         for item in candidates}
                context = dict(scenario=scenario, n_train=n_train, seed=seed)
                for method in METHODS:
                    selected = selections[method]
                    metrics.append(dict(context, method=method, features="|".join(selected.features),
                        complexity=selected.complexity, observed_states=len(selected.model.counts_by_state),
                        shortlist_size=len(shortlists[method]) if method in shortlists else 1,
                        essential_retained=int(essential.issubset(selected.features)),
                        exact_feature_recovery=int(essential == set(selected.features)),
                        validation_nll=selected.validation_nll, **risks[selected.features]))
                diagnosed = selection_diagnostics(selections, shortlists, risks)
                diagnostics.extend(dict(context, method=method, **diagnosed[method]) for method in SELECTORS)
    summary, comparison, paired, efficiency = _summarize(metrics, diagnostics, protocol)
    for name, rows in (("metrics", metrics), ("diagnostics", diagnostics), ("summary", summary),
                       ("comparison", comparison), ("paired_differences", paired),
                       ("sample_efficiency", efficiency)):
        _write_csv(output_dir / f"{name}.csv", rows)
    return metadata
