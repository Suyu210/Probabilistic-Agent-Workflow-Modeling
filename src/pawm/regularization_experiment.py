"""Small, controlled state-selection experiments with independent decision contexts.

The existing State fields are containers for binary variables, not realistic task
semantics. Every context is one independent example; no trajectory, future action,
or position is used to construct a feature. Success and cost are unused placeholders.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from .schema import Example, State
from .state_regularization import (
    choose_penalized,
    choose_regularization,
    choose_validation,
    evaluate_model,
    fit_candidates,
)


SCENARIOS = ("single_signal", "interaction")
FEATURE_NAMES = (
    "previous_tool_type", "evidence_flag", "error_flag", "budget_bucket", "current_phase",
)
DOMAINS = dict(zip(FEATURE_NAMES, (
    ("tool_0", "tool_1"), ("evidence_0", "evidence_1"),
    ("error_0", "error_1"), ("budget_0", "budget_1"), ("phase_0", "phase_1"),
)))
LABELS = ("action_0", "action_1")
COEFFICIENTS = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
METHODS = ("coarse", "fine", "regularized", "validation_only")


def true_action_probability(
    scenario: str, x1: int, x2: int, flip_probability: float = 0.1,
) -> float:
    """Return P(action_1 | x1,x2); nuisance bits do not change this probability."""
    if scenario not in SCENARIOS or x1 not in (0, 1) or x2 not in (0, 1):
        raise ValueError("Expected a supported scenario and binary signal variables")
    if not 0 <= flip_probability < 0.5:
        raise ValueError("flip_probability must lie in [0, 0.5)")
    signal = x1 if scenario == "single_signal" else x1 ^ x2
    return 1.0 - flip_probability if signal else flip_probability


def _random_stream(scenario: str, seed: int, split: str, stream: str) -> random.Random:
    digest = hashlib.sha256(f"{scenario}|{seed}|{split}|{stream}".encode()).digest()
    return random.Random(int.from_bytes(digest, "big"))


def generate_examples(
    scenario: str, n_examples: int, seed: int, split: str,
    flip_probability: float = 0.1,
) -> list[Example]:
    """Generate all five bits irrespective of the candidate feature budget.

    Separate feature and label-noise streams preserve identical data across
    feature-budget conditions. Calling with a larger n extends the same prefix.
    """
    true_action_probability(scenario, 0, 0, flip_probability)
    if n_examples < 1:
        raise ValueError("n_examples must be positive")
    context_rng = _random_stream(scenario, seed, split, "context")
    flip_rng = _random_stream(scenario, seed, split, "label_flip")
    examples = []
    for index in range(n_examples):
        bits = [context_rng.getrandbits(1) for _ in FEATURE_NAMES]
        fields = {name: DOMAINS[name][bit] for name, bit in zip(FEATURE_NAMES, bits)}
        signal = bits[0] if scenario == "single_signal" else bits[0] ^ bits[1]
        action = signal ^ int(flip_rng.random() < flip_probability)
        examples.append(Example(
            trace_id=f"{scenario}/{seed}/{split}/{index:06d}",
            step_index=0,
            state=State(task_type="controlled", **fields),
            action=LABELS[action], success=True, cost_tokens=0, latency_ms=0,
        ))
    return examples


def features_for_noise(noise_bits: int) -> tuple[str, ...]:
    if noise_bits not in (0, 3):
        raise ValueError("noise_bits must be 0 or 3")
    return FEATURE_NAMES[:2 + noise_bits]


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    files = ("src/pawm/state_regularization.py", "src/pawm/regularization_experiment.py",
             "experiments/run_state_regularization.py")
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}


def run_pilot(
    output_dir: str | Path,
    *,
    sample_sizes: Iterable[int] = (100, 300, 1000),
    seeds: Iterable[int] = range(5),
    noise_counts: Iterable[int] = (0, 3),
    validation_size: int = 500,
    test_size: int = 2000,
) -> dict:
    """Run a fixed pilot; validation selects candidates before test is evaluated."""
    sample_sizes, seeds, noise_counts = tuple(sample_sizes), tuple(seeds), tuple(noise_counts)
    if not sample_sizes or any(n < 1 for n in sample_sizes):
        raise ValueError("sample_sizes must contain positive integers")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty and unique")
    if len(set(sample_sizes)) != len(sample_sizes) or len(set(noise_counts)) != len(noise_counts):
        raise ValueError("sample_sizes and noise_counts must be unique")
    if not noise_counts or validation_size < 1 or test_size < 1:
        raise ValueError("noise_counts and both evaluation splits must be nonempty")
    for noise in noise_counts:
        features_for_noise(noise)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "protocol_version": "0.1",
        "purpose": "Controlled next-action prediction; not execution or reuse reliability",
        "independent_unit": "One constructed pre-action context per unique trace_id",
        "scenarios": {
            "single_signal": "action_bit = x1 XOR Bernoulli(0.1)",
            "interaction": "action_bit = x1 XOR x2 XOR Bernoulli(0.1)",
        },
        "feature_mapping": dict(zip(FEATURE_NAMES, ("x1", "x2", "z1", "z2", "z3"))),
        "feature_distribution": "All five bits are independent Bernoulli(0.5), drawn before label",
        "noise_counts": list(noise_counts),
        "noise_definition": "Number of extra nuisance bits z1,z2,z3 available to candidates; x2 is also irrelevant in single_signal",
        "sample_sizes": list(sample_sizes), "seeds": list(seeds),
        "validation_size": validation_size, "test_size": test_size,
        "labels": list(LABELS), "alpha": 1.0, "flip_probability": 0.1,
        "candidate_bank": "Every subset of x1,x2 and available nuisance bits, including the empty subset",
        "candidate_counts": {str(noise): 2 ** len(features_for_noise(noise)) for noise in noise_counts},
        "complexity": "Full Cartesian state count * (number of labels - 1)",
        "coefficient_grid": list(COEFFICIENTS),
        "objective": "mean training NLL + coefficient * complexity / n_train",
        "selection": "Each coefficient selects a training-objective minimizer; validation NLL selects the coefficient. Ties prefer lower complexity.",
        "methods": {
            "coarse": "Fixed x1 only", "fine": "All available features",
            "regularized": "Penalized training selection, coefficient selected using validation",
            "validation_only": "Direct validation-NLL selection from the same candidate bank",
        },
        "pairing": "Data independent of noise_count; shared training prefixes across sample sizes; independent split and replicate streams via SHA256 seed derivation",
        "test_use": "Evaluated only after all method and penalty-path selections are frozen. Candidate and path test scores are descriptive diagnostics only.",
        "scope": "Five paired seeds are a pilot, not a confirmatory statistical claim",
        "condition_count": len(SCENARIOS) * len(noise_counts) * len(sample_sizes) * len(seeds),
        "python_version": platform.python_version(), "source_sha256": _source_hashes(),
    }
    # Save the complete predetermined design before any fitting or test evaluation.
    (output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    metrics, candidates_output, penalty_output, paired = [], [], [], []
    for scenario in SCENARIOS:
        for seed in seeds:
            full_train = generate_examples(scenario, max(sample_sizes), seed, "train")
            validation = generate_examples(scenario, validation_size, seed, "validation")
            test = generate_examples(scenario, test_size, seed, "test")
            for noise_bits in noise_counts:
                available = features_for_noise(noise_bits)
                for n_train in sample_sizes:
                    train = full_train[:n_train]
                    candidates = fit_candidates(train, validation, available, DOMAINS, LABELS, alpha=1.0)
                    by_features = {tuple(sorted(c.features)): c for c in candidates}
                    regularized, coefficient = choose_regularization(candidates, COEFFICIENTS, n_train)
                    selections = {
                        "coarse": by_features[("previous_tool_type",)],
                        "fine": by_features[tuple(sorted(available))],
                        "regularized": regularized,
                        "validation_only": choose_validation(candidates),
                    }
                    path = [(c, choose_penalized(candidates, c, n_train)) for c in COEFFICIENTS]
                    # Selection is now frozen. No function below this point chooses a model.
                    test_scores = {c.features: evaluate_model(c.model, test) for c in candidates}
                    context = dict(scenario=scenario, noise_bits=noise_bits, n_train=n_train, seed=seed)

                    def describe(candidate):
                        scores = test_scores[candidate.features]
                        return dict(features="|".join(candidate.features), complexity=candidate.complexity,
                                    n_states=2 ** len(candidate.features), train_nll=candidate.train_nll,
                                    validation_nll=candidate.validation_nll, test_nll=scores["nll"],
                                    test_accuracy=scores["accuracy"])

                    for method in METHODS:
                        metrics.append(dict(context, method=method,
                                            coefficient=coefficient if method == "regularized" else "",
                                            **describe(selections[method])))
                    candidates_output.extend(dict(context, **describe(c)) for c in candidates)
                    penalty_output.extend(dict(context, coefficient=c, **describe(candidate)) for c, candidate in path)
                    regularized_nll = test_scores[regularized.features]["nll"]
                    for comparator in ("coarse", "fine", "validation_only"):
                        other = selections[comparator]
                        other_nll = test_scores[other.features]["nll"]
                        paired.append(dict(context, comparison=f"regularized_minus_{comparator}",
                                           regularized_test_nll=regularized_nll, comparator_test_nll=other_nll,
                                           test_nll_difference=regularized_nll - other_nll,
                                           complexity_difference=regularized.complexity - other.complexity))

    groups = defaultdict(list)
    for row in metrics:
        groups[(row["scenario"], row["noise_bits"], row["n_train"], row["method"])].append(row)
    summary = []
    for key, rows in sorted(groups.items()):
        entry = dict(zip(("scenario", "noise_bits", "n_train", "method"), key))
        entry["n_replicates"] = len(rows)
        for metric in ("complexity", "n_states", "train_nll", "validation_nll", "test_nll", "test_accuracy"):
            values = [row[metric] for row in rows]
            entry[f"{metric}_mean"] = statistics.mean(values)
            entry[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else ""
        summary.append(entry)
    for name, rows in (("metrics", metrics), ("candidate_metrics", candidates_output),
                       ("penalty_path", penalty_output), ("summary", summary), ("paired_differences", paired)):
        _write_csv(output_dir / f"{name}.csv", rows)
    return protocol
