"""Separate operational costs of state selection and scalar confidence fitting."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import random
import statistics
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

from .candidate_expansion import fit_training_candidates, penalty_shortlist, score_validation
from .confidence_regularization import ShrunkModel, build_confidence_cache, solve_shrinkage
from .regularization_experiment import DOMAINS, FEATURE_NAMES, LABELS, generate_examples
from .state_regularization import CandidateFit, ProjectedStateModel, choose_validation

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "research/state_regularization/confidence_protocol.json"
METHODS = ("regularized", "regularized_clean", "regularized_robust", "fine_robust", "validation_robust")
TIME_FIELDS = ("fit_ms", "base_selection_ms", "base_ms", "confidence_cache_ms",
               "confidence_optimization_ms", "total_ms", "prediction_us")


def benchmark_method(method, train, validation, queries, coefficients, *, alpha=1.0,
                     mix_weight=0.5, reference_input_flip=0.2,
                     tolerance=1e-6, max_bisections=30):
    """Fresh base fit and optional calibration; return base candidate and timing row."""
    if method not in METHODS or not train or not validation or not queries:
        raise ValueError("supported method and nonempty splits required")
    started = perf_counter_ns()
    if method == "fine_robust":
        features = tuple(sorted(FEATURE_NAMES))
        model = ProjectedStateModel(features, DOMAINS, LABELS, alpha)
        model.fit(train)
        selected = CandidateFit(features, model.complexity, model, math.nan, math.inf)
        fitted_at = perf_counter_ns()
        fitted_count, validated_count = 1, 0
    else:
        direct = method == "validation_robust"
        candidates = fit_training_candidates(train, FEATURE_NAMES, DOMAINS, LABELS,
                                             alpha, score_training=not direct)
        fitted_at = perf_counter_ns()
        pool = candidates if direct else penalty_shortlist(candidates, coefficients, len(train), 1)
        selected = choose_validation(score_validation(pool, validation))
        fitted_count, validated_count = len(candidates), len(pool)
    base_at = perf_counter_ns()
    cache_ns = optimization_ns = cache_size = iterations = 0
    shrinkage = bracket_width = 0.0
    objective = ""
    predictor = selected.model
    if method != "regularized":
        cache_started = perf_counter_ns()
        cache = build_confidence_cache(selected.model, validation,
                                       0.0 if method == "regularized_clean" else mix_weight,
                                       reference_input_flip)
        cache_at = perf_counter_ns()
        solution = solve_shrinkage(cache, len(LABELS), tolerance, max_bisections)
        solved_at = perf_counter_ns()
        cache_ns, optimization_ns = cache_at - cache_started, solved_at - cache_at
        cache_size, iterations = len(cache), solution.iterations
        shrinkage, bracket_width, objective = solution.shrinkage, solution.bracket_width, solution.objective
        predictor = ShrunkModel(selected.model, shrinkage)
    finished = perf_counter_ns()
    checksum = 0.0
    prediction_started = perf_counter_ns()
    for example in queries:
        checksum += predictor.predict_proba(example)[LABELS[1]]
    prediction_ns = perf_counter_ns() - prediction_started
    return selected, {
        "method": method, "fit_ms": (fitted_at - started) / 1e6,
        "base_selection_ms": (base_at - fitted_at) / 1e6,
        "base_ms": (base_at - started) / 1e6,
        "confidence_cache_ms": cache_ns / 1e6,
        "confidence_optimization_ms": optimization_ns / 1e6,
        "total_ms": (finished - started) / 1e6,
        "prediction_us": prediction_ns / len(queries) / 1e3,
        "prediction_batch_ns": prediction_ns, "prediction_queries": len(queries),
        "prediction_checksum": checksum, "n_candidates_fitted": fitted_count,
        "n_candidates_validated": validated_count, "confidence_cache_size": cache_size,
        "shrinkage": shrinkage, "solver_iterations": iterations,
        "solver_bracket_width": bracket_width, "calibration_objective": objective,
        "selected_complexity": selected.complexity,
        "selected_observed_states": len(selected.model.counts_by_state),
        "selected_features": "|".join(selected.features),
    }


def summarize_runtime(rows):
    groups = defaultdict(list)
    keys = ("n_train", "n_validation", "method")
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    for key, group in sorted(groups.items()):
        result = dict(zip(keys, key), n_repeats=len(group))
        for field in TIME_FIELDS:
            values = [row[field] for row in group]
            q = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else values * 3
            result.update({f"{field}_median": statistics.median(values), f"{field}_q1": q[0],
                           f"{field}_q3": q[2], f"{field}_iqr": q[2] - q[0]})
        for field in ("n_candidates_fitted", "n_candidates_validated", "confidence_cache_size",
                      "shrinkage", "solver_iterations", "solver_bracket_width", "calibration_objective",
                      "selected_complexity", "selected_observed_states", "selected_features"):
            values = {row[field] for row in group}
            if len(values) != 1:
                raise ValueError(f"deterministic result changed across timing rounds: {field}")
            result[field] = values.pop()
        output.append(result)
    return output


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _source_hashes():
    paths = ("src/pawm/confidence_benchmark.py", "src/pawm/confidence_regularization.py",
             "src/pawm/candidate_expansion.py", "src/pawm/state_regularization.py",
             "src/pawm/regularization_experiment.py", "src/pawm/models.py", "src/pawm/schema.py",
             "experiments/benchmark_confidence.py")
    return {path: hashlib.sha256((ROOT / path).read_text(encoding="utf-8").replace(
        "\r\n", "\n").replace("\r", "\n").encode("utf-8")).hexdigest() for path in paths}


def run_benchmark(output_dir, protocol):
    runtime, confidence = protocol["runtime"], protocol["confidence"]
    methods, sizes = tuple(runtime["methods"]), tuple(runtime["sample_sizes"])
    warmup, repeats, query_count = (runtime[key] for key in
                                  ("warmup_rounds", "measured_rounds", "prediction_queries"))
    if (not methods or len(set(methods)) != len(methods) or any(m not in METHODS for m in methods)
            or not sizes or any(n < 1 for n in sizes) or len(set(sizes)) != len(sizes)
            or warmup < 0 or repeats < 1 or query_count < 1 or runtime["validation_size"] < 1):
        raise ValueError("valid unique methods/sizes and positive timing settings required")
    if runtime["training_label_corruption"] != 0:
        raise ValueError("the frozen timing protocol uses uncorrupted training labels")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    order_rng, rows = random.Random(runtime["order_seed"]), []
    for n_train in sizes:
        scenario, seed, m = runtime["scenario"], runtime["data_seed"], runtime["validation_size"]
        train = generate_examples(scenario, n_train, seed, "confidence_train", protocol["base_flip_probability"])
        validation = generate_examples(scenario, m, seed, "confidence_validation", protocol["base_flip_probability"])
        queries = generate_examples(scenario, query_count, seed, "confidence_queries", protocol["base_flip_probability"])
        for round_index in range(-warmup, repeats):
            order = list(methods)
            order_rng.shuffle(order)
            for order_position, method in enumerate(order):
                _, row = benchmark_method(
                    method, train, validation, queries, protocol["coefficient_grid"], alpha=protocol["alpha"],
                    mix_weight=confidence["robust_mix_weight"], reference_input_flip=confidence["reference_input_flip"],
                    tolerance=confidence["lambda_tolerance"], max_bisections=confidence["max_bisections"])
                if round_index >= 0:
                    rows.append(dict(n_train=n_train, n_validation=m, round=round_index,
                                     order_position=order_position, **row))
    _write_csv(output_dir / "runtime_raw.csv", rows)
    _write_csv(output_dir / "runtime_summary.csv", summarize_runtime(rows))
    metadata = {
        "case_count": len(sizes), "measured_run_count": len(rows),
        "python_version": platform.python_version(), "os": platform.system(),
        "os_release": platform.release(), "machine": platform.machine(), "processor": platform.processor(),
        "clock": "time.perf_counter_ns", "source_sha256": _source_hashes(),
        "source_hash_rule": "UTF-8 text with normalized LF newlines",
        "total_boundary": "Fresh base fitting/selection, confidence cache, scalar solve, wrapper construction and dispatch; excludes prediction, data generation, population risk, IO and teardown.",
        "prediction_boundary": "Frozen query batch, predict_proba plus scalar checksum, reported per query.",
        "data_streams": ["confidence_train", "confidence_validation", "confidence_queries"],
        "summary": "Median and inclusive quartiles over sequential warmed rounds with randomized method order.",
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata
