"""Separate state fitting, reusable confidence caching and beta-path solving.

Every method fits one fresh candidate bank. Timings exclude data generation,
population evaluation and output serialization. Existing result directories
are never overwritten, and provenance is saved before measured execution.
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
from time import perf_counter_ns

from .candidate_expansion import fit_training_candidates, penalty_shortlist, score_validation
from .confidence_path import BETA_GRID, build_path_cache, solve_confidence_path
from .confidence_regularization import build_confidence_cache, solve_shrinkage
from .regularization_experiment import COEFFICIENTS, DOMAINS, FEATURE_NAMES, LABELS, generate_examples
from .state_regularization import choose_validation


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "research/state_regularization/tradeoff_protocol.json"
METHODS = ("original_state", "single_beta", "beta_path", "naive_beta_path")
TIME_FIELDS = ("base_ms", "cache_ms", "solve_ms", "calibration_ms", "dispatch_ms", "total_ms")
RESULT_FIELDS = ("n_base_fits", "n_candidates_fitted", "n_candidates_validated", "cache_build_count",
                 "cache_entries_built", "largest_cache_entries", "n_beta_solutions",
                 "beta_values", "shrinkages", "objectives", "solver_iterations_total",
                 "max_bracket_width", "selected_complexity", "selected_observed_states", "selected_features")


def benchmark_method(method, train, validation, coefficients, *, beta_grid=BETA_GRID,
                     alpha=1.0, reference_input_flip=0.2, tolerance=1e-6, max_bisections=30):
    """Return the selected base and an operational timing/accounting record."""
    if method not in METHODS or not train or not validation:
        raise ValueError("supported method and nonempty training/validation required")
    if tuple(beta_grid) != tuple(BETA_GRID):
        raise ValueError("beta grid must match the frozen six-point path")
    betas = () if method == "original_state" else (0.5,) if method == "single_beta" else tuple(beta_grid)
    started = perf_counter_ns()
    candidates = fit_training_candidates(train, FEATURE_NAMES, DOMAINS, LABELS,
                                         alpha=alpha, score_training=True)
    pool = penalty_shortlist(candidates, coefficients, len(train), top_k=1)
    selected = choose_validation(score_validation(pool, validation))
    base_at = perf_counter_ns()
    cache_ns = solve_ns = cache_builds = entries_built = largest_cache = 0
    solutions = []
    if method in ("single_beta", "beta_path"):
        cache_started = perf_counter_ns()
        cache = build_path_cache(selected.model, validation, reference_input_flip)
        cache_at = perf_counter_ns()
        points = solve_confidence_path(cache, betas, tolerance=tolerance, max_bisections=max_bisections)
        solved_at = perf_counter_ns()
        cache_ns, solve_ns = cache_at - cache_started, solved_at - cache_at
        cache_builds, entries_built = 1, len(cache.probabilities)
        largest_cache = entries_built
        solutions = [(point.beta, point) for point in points]
    elif method == "naive_beta_path":
        for beta in betas:
            cache_started = perf_counter_ns()
            cache = build_confidence_cache(selected.model, validation, beta, reference_input_flip)
            cache_at = perf_counter_ns()
            solution = solve_shrinkage(cache, len(LABELS), tolerance, max_bisections)
            solved_at = perf_counter_ns()
            cache_ns += cache_at - cache_started
            solve_ns += solved_at - cache_at
            cache_builds += 1
            entries_built += len(cache)
            largest_cache = max(largest_cache, len(cache))
            solutions.append((beta, solution))
    # The original method is complete when its state selection is available.
    finished = base_at if method == "original_state" else perf_counter_ns()
    base_ns, total_ns = base_at - started, finished - started
    return selected, dict(
        method=method, base_ms=base_ns / 1e6, cache_ms=cache_ns / 1e6, solve_ms=solve_ns / 1e6,
        calibration_ms=(finished - base_at) / 1e6,
        dispatch_ms=(total_ns - base_ns - cache_ns - solve_ns) / 1e6, total_ms=total_ns / 1e6,
        n_base_fits=1, n_candidates_fitted=len(candidates), n_candidates_validated=len(pool),
        cache_build_count=cache_builds, cache_entries_built=entries_built,
        largest_cache_entries=largest_cache, n_beta_solutions=len(solutions),
        beta_values=json.dumps([beta for beta, _ in solutions]),
        shrinkages=json.dumps([point.shrinkage for _, point in solutions]),
        objectives=json.dumps([point.objective for _, point in solutions]),
        solver_iterations_total=sum(point.iterations for _, point in solutions),
        max_bracket_width=max((point.bracket_width for _, point in solutions), default=0.0),
        selected_complexity=selected.complexity, selected_observed_states=len(selected.model.counts_by_state),
        selected_features="|".join(selected.features))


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
            quartiles = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else values * 3
            result.update({field + "_median": statistics.median(values), field + "_q1": quartiles[0],
                           field + "_q3": quartiles[2], field + "_iqr": quartiles[2] - quartiles[0]})
        for field in RESULT_FIELDS:
            values = {row[field] for row in group}
            if len(values) != 1:
                raise ValueError(f"deterministic work/result changed across rounds: {field}")
            result[field] = values.pop()
        output.append(result)
    return output


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _source_hashes():
    paths = ("src/pawm/tradeoff_benchmark.py", "src/pawm/confidence_path.py",
             "src/pawm/confidence_regularization.py", "src/pawm/candidate_expansion.py",
             "src/pawm/state_regularization.py", "src/pawm/regularization_experiment.py",
             "src/pawm/models.py", "src/pawm/schema.py", "experiments/benchmark_tradeoff.py")
    return {name: hashlib.sha256((ROOT / name).read_text(encoding="utf-8").replace(
        "\r\n", "\n").replace("\r", "\n").encode("utf-8")).hexdigest() for name in paths}


def _validate_protocol(protocol):
    runtime = protocol["runtime"]
    for field, minimum in (("warmup_rounds", 0), ("measured_rounds", 1), ("validation_size", 1),
                           ("data_seed", 0), ("order_seed", 0)):
        if type(runtime[field]) is not int or runtime[field] < minimum:
            raise ValueError(f"{field} must be an integer >= {minimum}")
    sizes = runtime["sample_sizes"]
    if (not sizes or len(set(sizes)) != len(sizes)
            or any(type(size) is not int or size < 1 for size in sizes)):
        raise ValueError("sample sizes must be distinct positive integers")
    confidence = protocol["confidence"]
    if (tuple(runtime["methods"]) != METHODS or runtime["scenario"] != "interaction"
            or runtime["training_label_corruption"] != 0 or protocol["alpha"] != 1.0
            or protocol["base_flip_probability"] != 0.1 or tuple(protocol["beta_grid"]) != tuple(BETA_GRID)
            or tuple(protocol["coefficient_grid"]) != COEFFICIENTS
            or confidence["reference_input_flip"] != 0.2 or confidence["lambda_tolerance"] != 1e-6
            or confidence["max_bisections"] != 30):
        raise ValueError("runtime specification must match the frozen tradeoff design")


def run_benchmark(output_dir, protocol=None):
    if protocol is None:
        protocol = json.loads(DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    protocol = json.loads(json.dumps(protocol))
    _validate_protocol(protocol)
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Output directory is not empty; preserve prior timing results")
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime, confidence = protocol["runtime"], protocol["confidence"]
    methods, sizes = tuple(runtime["methods"]), tuple(runtime["sample_sizes"])
    repeats, warmup = runtime["measured_rounds"], runtime["warmup_rounds"]
    metadata = dict(
        case_count=len(sizes), measured_run_count=len(sizes) * len(methods) * repeats,
        warmup_run_count=len(sizes) * len(methods) * warmup,
        python_version=platform.python_version(), os=platform.system(), os_release=platform.release(),
        machine=platform.machine(), processor=platform.processor(), clock="time.perf_counter_ns",
        source_hash_normalization="UTF-8 source text with CRLF and CR normalized to LF",
        source_sha256=_source_hashes(), data_streams=["tradeoff_train", "tradeoff_validation"],
        total_boundary="One fresh base fit/selection plus confidence cache and solve; excludes data generation, population risk, IO and teardown",
        phase_identity="total=base+cache+solve+dispatch; calibration=cache+solve+dispatch, both totals measured directly",
        cache_entry_scope="Entries built equals correct-label prediction calls; largest cache is one cache object, not peak process memory",
        comparison_scope="Same beta predictors; shared solver also calculates clean/reference objective diagnostics; naive repeats original build and scalar solve",
        summary="Median and inclusive quartiles across warmed, randomized-order, sequential rounds",
    )
    # Persist the frozen protocol and source fingerprints before any timing run.
    for name, value in (("protocol", protocol), ("metadata", metadata)):
        (output_dir / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    rng, rows = random.Random(runtime["order_seed"]), []
    for n_train in sizes:
        scenario, seed, m = runtime["scenario"], runtime["data_seed"], runtime["validation_size"]
        train = generate_examples(scenario, n_train, seed, "tradeoff_train", protocol["base_flip_probability"])
        validation = generate_examples(scenario, m, seed, "tradeoff_validation", protocol["base_flip_probability"])
        for round_index in range(-warmup, repeats):
            order = list(methods)
            rng.shuffle(order)
            for position, method in enumerate(order):
                _, row = benchmark_method(method, train, validation, protocol["coefficient_grid"],
                    beta_grid=protocol["beta_grid"], alpha=protocol["alpha"],
                    reference_input_flip=confidence["reference_input_flip"],
                    tolerance=confidence["lambda_tolerance"], max_bisections=confidence["max_bisections"])
                if round_index >= 0:
                    rows.append(dict(n_train=n_train, n_validation=m, round=round_index,
                                     order_position=position, **row))
    _write_csv(output_dir / "runtime_raw.csv", rows)
    _write_csv(output_dir / "runtime_summary.csv", summarize_runtime(rows))
    return metadata
