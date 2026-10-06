"""Frozen supplementary study of validation-limited state selection.

Exact population risks diagnose already-selected models under the synthetic
distribution. They never determine an operational model or penalty coefficient.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import statistics
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from .regularization_experiment import (
    COEFFICIENTS, DOMAINS, FEATURE_NAMES, LABELS, METHODS, SCENARIOS,
    generate_examples, true_action_probability,
)
from .schema import Example, State
from .state_regularization import (
    choose_penalized, choose_regularization, choose_validation, evaluate_model,
    fit_candidates,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "research/state_regularization/validation_protocol.json"
GROUP_FIELDS = ("scenario", "n_train", "n_validation")


def population_examples(scenario: str, flip_probability: float = 0.1):
    """Yield each context and its true P(action_1); contexts have mass 1/32."""
    for bits in product((0, 1), repeat=len(FEATURE_NAMES)):
        fields = {name: DOMAINS[name][bit] for name, bit in zip(FEATURE_NAMES, bits)}
        example = Example(
            trace_id="population/" + "".join(map(str, bits)), step_index=0,
            state=State(task_type="controlled", **fields), action=LABELS[0],
            success=True, cost_tokens=0, latency_ms=0,
        )
        yield example, true_action_probability(scenario, bits[0], bits[1], flip_probability)


def exact_population_risk(model, scenario: str, flip_probability: float = 0.1) -> float:
    """Expected natural-log loss, summing both actions for every possible context."""
    losses = []
    for example, p1 in population_examples(scenario, flip_probability):
        probabilities = model.predict_proba(example)
        losses.append(-(1 - p1) * math.log(probabilities[LABELS[0]])
                      - p1 * math.log(probabilities[LABELS[1]]))
    return math.fsum(losses) / len(losses)


def freeze_selections(candidates, coefficients, n_train):
    """Select using only training/validation losses; retain unique path models."""
    by_features = {candidate.features: candidate for candidate in candidates}
    regularized, coefficient = choose_regularization(candidates, coefficients, n_train)
    selections = {
        "coarse": by_features[(FEATURE_NAMES[0],)],
        "fine": by_features[tuple(sorted(FEATURE_NAMES))],
        "regularized": regularized,
        "validation_only": choose_validation(candidates),
    }
    shortlist = {
        candidate.features: candidate
        for value in coefficients
        for candidate in (choose_penalized(candidates, value, n_train),)
    }
    return selections, coefficient, tuple(shortlist.values())


def selection_diagnostics(selections, shortlist, risks):
    """Post-selection decomposition D = restriction cost + E_path - E_full."""
    full_best = min(risks.values())
    shortlist_best = min(risks[item.features] for item in shortlist)
    regularized, direct = selections["regularized"], selections["validation_only"]
    restriction = shortlist_best - full_best
    path_regret = risks[regularized.features] - shortlist_best
    full_regret = risks[direct.features] - full_best
    difference = risks[regularized.features] - risks[direct.features]
    residual = difference - (restriction + path_regret - full_regret)
    if min(restriction, path_regret, full_regret) < -1e-12 or abs(residual) > 1e-12:
        raise ArithmeticError("Population-risk decomposition failed")
    return dict(
        shortlist_size=len(shortlist), full_oracle_risk=full_best,
        shortlist_oracle_risk=shortlist_best, restriction_cost=restriction,
        regularized_selection_regret=path_regret, validation_selection_regret=full_regret,
        risk_difference=difference,
        complexity_difference=regularized.complexity - direct.complexity,
        decomposition_residual=residual,
    )


def _validate_protocol(protocol):
    for key in ("sample_sizes", "validation_sizes", "seeds"):
        values = protocol[key]
        minimum = 0 if key == "seeds" else 1
        if not values or len(set(values)) != len(values) or any(
            type(value) is not int or value < minimum for value in values
        ):
            raise ValueError(f"{key} must contain distinct integers >= {minimum}")
    if not protocol["scenarios"] or len(set(protocol["scenarios"])) != len(protocol["scenarios"]):
        raise ValueError("scenarios must be nonempty and unique")
    if any(scenario not in SCENARIOS for scenario in protocol["scenarios"]):
        raise ValueError("unsupported scenario")
    if (protocol["noise_bits"] != 3 or protocol["alpha"] != 1.0
            or protocol["flip_probability"] != 0.1
            or tuple(protocol["coefficient_grid"]) != COEFFICIENTS
            or tuple(protocol["methods"]) != METHODS):
        raise ValueError("Model specification must match the frozen study")
    if type(protocol["bootstrap"]["resamples"]) is not int or protocol["bootstrap"]["resamples"] < 1:
        raise ValueError("bootstrap resamples must be a positive integer")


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


def _summarize(metrics, diagnostics, protocol):
    groups, paired_groups = defaultdict(list), defaultdict(list)
    for row in metrics:
        groups[tuple(row[field] for field in (*GROUP_FIELDS, "method"))].append(row)
    summary = [
        dict(zip((*GROUP_FIELDS, "method"), key), n_replicates=len(rows), **_moments(
            rows, ("population_nll", "validation_nll", "complexity",
                   "essential_retained", "exact_feature_recovery")))
        for key, rows in sorted(groups.items())
    ]
    for row in diagnostics:
        paired_groups[tuple(row[field] for field in GROUP_FIELDS)].append(row)
    rng = np.random.default_rng(protocol["bootstrap"]["seed"])
    comparisons = []
    diagnostic_fields = (
        "risk_difference", "complexity_difference", "shortlist_size", "restriction_cost",
        "regularized_selection_regret", "validation_selection_regret",
    )
    for key, rows in sorted(paired_groups.items()):
        differences = np.array([row["risk_difference"] for row in rows])
        indices = rng.integers(len(rows), size=(protocol["bootstrap"]["resamples"], len(rows)))
        low, high = np.percentile(differences[indices].mean(axis=1), [2.5, 97.5])
        comparisons.append(dict(
            zip(GROUP_FIELDS, key), n_replicates=len(rows), **_moments(rows, diagnostic_fields),
            ci95_low=float(low), ci95_high=float(high),
        ))
    return summary, comparisons


def run_study(output_dir: str | Path, protocol: dict | None = None) -> dict:
    """Run the predeclared study; smaller protocol copies support unit tests."""
    if protocol is None:
        protocol = json.loads(DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    protocol = json.loads(json.dumps(protocol))
    _validate_protocol(protocol)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = (
        "src/pawm/state_regularization.py", "src/pawm/regularization_experiment.py",
        "src/pawm/selection_validation.py", "experiments/run_selection_validation.py",
    )
    metadata = dict(
        condition_count=math.prod(len(protocol[field]) for field in
                                 ("scenarios", "sample_sizes", "validation_sizes", "seeds")),
        python_version=platform.python_version(), numpy_version=np.__version__,
        source_hash_normalization="UTF-8 source text with CRLF and CR normalized to LF",
        source_sha256={name: hashlib.sha256((ROOT / name).read_text(encoding="utf-8")
                       .replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")).hexdigest()
                       for name in sources},
        population_evaluation="Exact expected NLL of a fitted model; not an oracle used for selection",
    )
    for name, content in (("protocol", protocol), ("metadata", metadata)):
        (output_dir / f"{name}.json").write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    metrics, diagnostics = [], []
    for scenario in protocol["scenarios"]:
        essential = {FEATURE_NAMES[0]} if scenario == "single_signal" else set(FEATURE_NAMES[:2])
        for seed in protocol["seeds"]:
            train = generate_examples(scenario, max(protocol["sample_sizes"]), seed, "train")
            validation = generate_examples(scenario, max(protocol["validation_sizes"]), seed, "validation")
            for n_train in protocol["sample_sizes"]:
                smallest = min(protocol["validation_sizes"])
                candidates = fit_candidates(train[:n_train], validation[:smallest], FEATURE_NAMES,
                                            DOMAINS, LABELS, alpha=protocol["alpha"])
                frozen = []
                for n_validation in protocol["validation_sizes"]:
                    evaluated = candidates if n_validation == smallest else [
                        replace(item, validation_nll=evaluate_model(item.model, validation[:n_validation])["nll"])
                        for item in candidates
                    ]
                    selections, coefficient, shortlist = freeze_selections(
                        evaluated, protocol["coefficient_grid"], n_train)
                    frozen.append((n_validation, selections, coefficient, shortlist))
                # All validation-prefix decisions are now immutable. Only now reveal population risks.
                risks = {item.features: exact_population_risk(item.model, scenario) for item in candidates}
                for n_validation, selections, coefficient, shortlist in frozen:
                    context = dict(scenario=scenario, n_train=n_train, n_validation=n_validation, seed=seed)
                    for method in METHODS:
                        selected = selections[method]
                        metrics.append(dict(
                            context, method=method, features="|".join(selected.features),
                            complexity=selected.complexity,
                            coefficient=coefficient if method == "regularized" else "",
                            validation_nll=selected.validation_nll, population_nll=risks[selected.features],
                            essential_retained=int(essential.issubset(selected.features)),
                            exact_feature_recovery=int(essential == set(selected.features)),
                        ))
                    diagnostics.append(dict(context, **selection_diagnostics(selections, shortlist, risks)))
    summary, comparison = _summarize(metrics, diagnostics, protocol)
    for name, rows in (("metrics", metrics), ("diagnostics", diagnostics),
                       ("summary", summary), ("comparison", comparison)):
        _write_csv(output_dir / f"{name}.csv", rows)
    return metadata
