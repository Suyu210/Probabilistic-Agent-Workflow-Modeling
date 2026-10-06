"""Local operational timing of fixed models and candidate-selection methods."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import random
import statistics
from collections import defaultdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter_ns

from .candidate_expansion import fit_training_candidates, penalty_shortlist, score_validation
from .regularization_experiment import DOMAINS, FEATURE_NAMES, LABELS, generate_examples
from .state_regularization import CandidateFit, ProjectedStateModel, choose_validation

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "research/state_regularization/expansion_protocol.json"
METHODS = ("coarse", "fine", "regularized", "expanded_top2", "validation_only")
TIME_FIELDS = ("fit_ms", "shortlist_ms", "validation_selection_ms", "total_ms", "prediction_us")


def benchmark_method(method, train, validation, queries, feature_names, coefficients,
                     *, alpha=1.0, top_k=2):
    """Return the selected candidate and timings, with no data generation or IO.

    Total runs from fitting dispatch until the winner is available. Prediction,
    reporting, and object teardown are outside that total. No bank is amortized.
    """
    if method not in METHODS or not train or not validation or not queries:
        raise ValueError("supported method and nonempty data splits required")
    available = tuple(sorted(feature_names))
    started = perf_counter_ns()
    if method in ("coarse", "fine"):
        features = (FEATURE_NAMES[0],) if method == "coarse" else available
        model = ProjectedStateModel(features, DOMAINS, LABELS, alpha)
        model.fit(train)
        selected = CandidateFit(features, model.complexity, model, math.nan, math.inf)
        fitted_at = perf_counter_ns()
        fitted_count, validated_count = 1, 0
        shortlist_ns = validation_ns = 0
    else:
        candidates = fit_training_candidates(
            train, available, DOMAINS, LABELS, alpha,
            score_training=method != "validation_only")
        fitted_at = perf_counter_ns()
        if method == "validation_only":
            pool, shortlist_ns = candidates, 0
            shortlisted_at = fitted_at
        else:
            pool = penalty_shortlist(candidates, coefficients, len(train),
                                     top_k=top_k if method == "expanded_top2" else 1)
            shortlisted_at = perf_counter_ns()
            shortlist_ns = shortlisted_at - fitted_at
        selected = choose_validation(score_validation(pool, validation))
        validation_ns = perf_counter_ns() - shortlisted_at
        fitted_count, validated_count = len(candidates), len(pool)
    finished = perf_counter_ns()
    checksum = 0.0
    prediction_started = perf_counter_ns()
    for example in queries:
        checksum += selected.model.predict_proba(example)[LABELS[1]]
    prediction_ns = perf_counter_ns() - prediction_started
    return selected, {
        "method": method, "fit_ms": (fitted_at - started) / 1e6,
        "shortlist_ms": shortlist_ns / 1e6,
        "validation_selection_ms": validation_ns / 1e6,
        "total_ms": (finished - started) / 1e6,
        "prediction_us": prediction_ns / len(queries) / 1e3,
        "prediction_batch_ns": prediction_ns, "prediction_queries": len(queries),
        "prediction_checksum": checksum, "n_candidates_fitted": fitted_count,
        "n_candidates_validated": validated_count,
        "selected_complexity": selected.complexity,
        "selected_observed_states": len(selected.model.counts_by_state),
        "selected_features": "|".join(selected.features),
    }


def summarize_runtime(rows):
    """Median and linearly interpolated quartiles of independent timing rounds."""
    groups = defaultdict(list)
    keys = ("n_train", "n_validation", "n_features", "method")
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    for key, group in sorted(groups.items()):
        result = dict(zip(keys, key), n_repeats=len(group))
        for field in TIME_FIELDS:
            values = [row[field] for row in group]
            quartiles = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else values * 3
            result.update({f"{field}_median": statistics.median(values),
                           f"{field}_q1": quartiles[0], f"{field}_q3": quartiles[2],
                           f"{field}_iqr": quartiles[2] - quartiles[0]})
        for field in ("n_candidates_fitted", "n_candidates_validated", "selected_complexity",
                      "selected_observed_states", "selected_features"):
            values = {row[field] for row in group}
            if len(values) != 1:
                raise ValueError(f"deterministic selection changed across timing rounds: {field}")
            result[field] = values.pop()
        output.append(result)
    return output


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _source_hashes():
    paths = ("src/pawm/expansion_benchmark.py", "src/pawm/candidate_expansion.py",
             "src/pawm/state_regularization.py", "src/pawm/regularization_experiment.py",
             "src/pawm/models.py", "experiments/benchmark_candidate_expansion.py")
    return {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths}


def run_benchmark(output_dir, protocol):
    """Run the frozen sequential matrix; use small protocol copies only in tests."""
    runtime = protocol["runtime"]
    methods = tuple(protocol["methods"])
    if not methods or len(set(methods)) != len(methods) or any(m not in METHODS for m in methods):
        raise ValueError("methods must be supported and unique")
    warmup, repeats, queries_count = (runtime[key] for key in
                                    ("warmup_rounds", "measured_rounds", "prediction_queries"))
    cases = runtime["cases"]
    if warmup < 0 or repeats < 1 or queries_count < 1 or not cases:
        raise ValueError("positive measured rounds, queries, cases and nonnegative warmup required")
    if any(n < 1 or m < 1 or d not in range(2, 6) for n, m, d in cases):
        raise ValueError("positive sample sizes and two through five features required")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    order_rng = random.Random(runtime["order_seed"])
    rows = []
    for case_index, (n_train, n_validation, d) in enumerate(cases):
        scenario, seed = runtime["scenario"], runtime["data_seed"]
        train = generate_examples(scenario, n_train, seed, "runtime_train", protocol["flip_probability"])
        validation = generate_examples(scenario, n_validation, seed, "runtime_validation", protocol["flip_probability"])
        queries = generate_examples(scenario, queries_count, seed, "runtime_queries", protocol["flip_probability"])
        for round_index in range(-warmup, repeats):
            order = list(methods)
            order_rng.shuffle(order)
            for order_position, method in enumerate(order):
                _, timing = benchmark_method(
                    method, train, validation, queries, FEATURE_NAMES[:d],
                    protocol["coefficient_grid"], alpha=protocol["alpha"], top_k=protocol["top_k"])
                if round_index >= 0:
                    rows.append(dict(case_index=case_index, n_train=n_train,
                                     n_validation=n_validation, n_features=d,
                                     round=round_index, order_position=order_position, **timing))
    _write_csv(output_dir / "runtime_raw.csv", rows)
    _write_csv(output_dir / "runtime_summary.csv", summarize_runtime(rows))
    try:
        numpy_version = version("numpy")
    except PackageNotFoundError:
        numpy_version = None
    metadata = {
        "case_count": len(cases), "measured_run_count": len(rows),
        "python_version": platform.python_version(), "python_implementation": platform.python_implementation(),
        "numpy_version": numpy_version, "numpy_used_for_timing": False,
        "os": platform.system(), "os_release": platform.release(),
        "machine": platform.machine(), "processor": platform.processor(),
        "clock": "time.perf_counter_ns", "source_sha256": _source_hashes(),
        "data_streams": ["runtime_train", "runtime_validation", "runtime_queries"],
        "total_boundary": "Fitting dispatch through available winner; includes phase and dispatch overhead, excludes prediction, reporting, data generation, IO, and object teardown.",
        "prediction_boundary": "2000-query batch under the frozen protocol; predict_proba plus scalar checksum accumulation, divided by query count. Tests may supply fewer queries.",
        "scope": "One process, fresh independent method fits, warmed execution, seeded random order; machine-specific timings, no portable speed guarantee.",
        "quartiles": "Linear interpolation on sorted observations, equivalent to inclusive sample quartiles.",
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata
