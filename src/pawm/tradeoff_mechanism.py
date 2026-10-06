"""A predeclared rule-corruption exposure, without fitted horizontal rescaling."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import statistics
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from .candidate_expansion import fit_training_candidates
from .confidence_path import build_path_cache, solve_confidence_path
from .confidence_regularization import ShrunkModel, solve_shrinkage
from .expansion_experiment import binary_entropy, freeze_selections
from .regularization_experiment import COEFFICIENTS, DOMAINS, FEATURE_NAMES, LABELS, SCENARIOS, generate_examples
from .robustness_evaluation import exact_corrupted_risk

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "research/state_regularization/mechanism_protocol.json"


def channel_flip_probability(scenario: str, reference_input_flip: float) -> float:
    """Probability that the input channel reverses the known binary rule."""
    if scenario not in SCENARIOS:
        raise ValueError("unsupported scenario")
    if not 0 < reference_input_flip < 0.5:
        raise ValueError("reference_input_flip must lie in (0, 0.5)")
    rho = reference_input_flip
    return rho if scenario == "single_signal" else 2 * rho * (1 - rho)


def exposure_beta(scenario: str, reference_input_flip: float, exposure: float) -> float:
    """Analytically match u = beta * delta; this mapping accepts no sample data."""
    delta = channel_flip_probability(scenario, reference_input_flip)
    if not math.isfinite(exposure) or not 0 <= exposure <= delta:
        raise ValueError("exposure must lie between zero and the channel rule-flip probability")
    return exposure / delta


def ideal_channel_cache(scenario, reference_input_flip, exposure, base_error):
    """Known ideal-channel law, used only in a separate deterministic sanity check."""
    if not 0 < base_error < 0.5:
        raise ValueError("base_error must lie in (0, 0.5)")
    beta = exposure_beta(scenario, reference_input_flip, exposure)
    delta = channel_flip_probability(scenario, reference_input_flip)
    reference_error = base_error + (1 - 2 * base_error) * delta
    mixed_error = (1 - beta) * base_error + beta * reference_error
    return [(1 - base_error, 1 - mixed_error), (base_error, mixed_error)]


def freeze_mechanism(base, validation, scenario, protocol):
    """Freeze all reference/exposure predictors before any population evaluation."""
    settings = protocol["confidence"]
    frozen = []
    for rho in protocol["reference_input_flips"]:
        mapping = [(u, exposure_beta(scenario, rho, u)) for u in sorted(protocol["exposures"])]
        cache = build_path_cache(base.model, validation, rho)
        path = solve_confidence_path(cache, [beta for _, beta in mapping],
            settings["lambda_tolerance"], settings["max_bisections"])
        for (u, beta), point in zip(mapping, path):
            frozen.append(dict(rho_ref=rho, u=u, beta=beta,
                delta=channel_flip_probability(scenario, rho), shrinkage=point.shrinkage,
                ideal_lambda=2 * u, lambda_error=point.shrinkage - 2 * u,
                absolute_lambda_error=abs(point.shrinkage - 2 * u),
                solver_iterations=point.iterations, bracket_width=point.bracket_width,
                validation_clean=point.clean_objective, validation_reference=point.reference_objective,
                validation_objective=point.objective, model=ShrunkModel(base.model, point.shrinkage)))
    return frozen


def ideal_checks(protocol):
    """Check lambda=2u against the actual scalar solver, without random samples."""
    rows = []
    options = protocol["confidence"]
    for scenario in protocol["scenarios"]:
        for error in protocol["ideal_base_errors"]:
            for rho in protocol["reference_input_flips"]:
                for u in protocol["exposures"]:
                    solution = solve_shrinkage(ideal_channel_cache(scenario, rho, u, error), 2,
                        options["lambda_tolerance"], options["max_bisections"])
                    rows.append(dict(scenario=scenario, base_error=error, rho_ref=rho, u=u,
                        beta=exposure_beta(scenario, rho, u), ideal_lambda=2 * u,
                        shrinkage=solution.shrinkage, lambda_error=solution.shrinkage - 2 * u,
                        absolute_lambda_error=abs(solution.shrinkage - 2 * u),
                        solver_iterations=solution.iterations, bracket_width=solution.bracket_width,
                        objective=solution.objective, mixed_error=error + (1 - 2 * error) * u,
                        bayes_risk=binary_entropy(error + (1 - 2 * error) * u)))
    return rows


def _moments(rows, fields):
    result = {}
    for field in fields:
        values = [row[field] for row in rows]
        result[field + "_mean"] = statistics.mean(values)
        result[field + "_sd"] = statistics.stdev(values) if len(values) > 1 else 0.0
    return result


def _group_summary(rows, keys, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return [dict(zip(keys, key), n_replicates=len(values), **_moments(values, fields))
            for key, values in sorted(groups.items())]


def summarize(rows):
    """Keep per-reference accuracy and same-fit same-u invariance separate."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["scenario"], row["n_train"], row["seed"], row["u"])].append(row)
    spreads, paired = [], []
    for key, values in sorted(groups.items()):
        values.sort(key=lambda row: row["rho_ref"])
        if len({row["rho_ref"] for row in values}) != len(values):
            raise ValueError("duplicate reference-channel records")
        if len({(row["features"], row["complexity"]) for row in values}) != 1:
            raise ValueError("reference channels must share one fitted base")
        lambdas = [row["shrinkage"] for row in values]
        clean_risks = [row["risk_clean"] for row in values]
        mixture_risks = [row["mixture_risk"] for row in values]
        context = dict(zip(("scenario", "n_train", "seed", "u"), key))
        spreads.append(dict(context, reference_count=len(values),
            lambda_min=min(lambdas), lambda_max=max(lambdas), lambda_range=max(lambdas) - min(lambdas),
            lambda_sd_across_references=statistics.stdev(lambdas) if len(lambdas) > 1 else 0.0,
            clean_risk_range=max(clean_risks) - min(clean_risks),
            mixture_risk_range=max(mixture_risks) - min(mixture_risks),
            essential_retained=values[0]["essential_retained"]))
        for first, second in combinations(values, 2):
            paired.append(dict(context, rho_ref_a=first["rho_ref"], rho_ref_b=second["rho_ref"],
                shrinkage_difference=second["shrinkage"] - first["shrinkage"],
                clean_risk_difference=second["risk_clean"] - first["risk_clean"],
                mixture_risk_difference=second["mixture_risk"] - first["mixture_risk"]))
    summary = _group_summary(rows, ("scenario", "n_train", "rho_ref", "u"),
        ("shrinkage", "lambda_error", "absolute_lambda_error", "risk_clean", "risk_reference",
         "mixture_risk", "mixture_excess_risk", "validation_clean", "validation_reference",
         "complexity", "essential_retained"))
    spread_summary = _group_summary(spreads, ("scenario", "n_train", "u"),
        ("lambda_range", "lambda_sd_across_references", "clean_risk_range", "mixture_risk_range",
         "essential_retained"))
    paired_summary = _group_summary(paired, ("scenario", "n_train", "u", "rho_ref_a", "rho_ref_b"),
        ("shrinkage_difference", "clean_risk_difference", "mixture_risk_difference"))
    return summary, spreads, spread_summary, paired, paired_summary


def _validate_protocol(protocol):
    for field in ("sample_sizes", "seeds"):
        values = protocol[field]
        minimum = 0 if field == "seeds" else 1
        if not values or len(set(values)) != len(values) or any(type(v) is not int or v < minimum for v in values):
            raise ValueError(f"{field} requires distinct integers >= {minimum}")
    scenarios = protocol["scenarios"]
    if not scenarios or len(set(scenarios)) != len(scenarios) or any(s not in SCENARIOS for s in scenarios):
        raise ValueError("scenarios must be unique and supported")
    if type(protocol["validation_size"]) is not int or protocol["validation_size"] < 1:
        raise ValueError("validation_size must be positive")
    if (protocol["training_label_corruption"] != [0.0] or protocol["alpha"] != 1.0
            or protocol["base_flip_probability"] != 0.1 or tuple(protocol["coefficient_grid"]) != COEFFICIENTS
            or protocol["reference_input_flips"] != [0.1, 0.2, 0.3]
            or protocol["exposures"] != [0.0, 0.025, 0.05, 0.075, 0.1]
            or protocol["ideal_base_errors"] != [0.05, 0.1, 0.2, 0.3]
            or protocol["data_streams"] != ["mechanism_train", "mechanism_validation"]
            or protocol["confidence"] != dict(lambda_tolerance=1e-6, max_bisections=30)):
        raise ValueError("specification differs from the frozen mechanism study")


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_study(output_dir, protocol=None):
    """Run the fixed mechanism design; tiny sample-size copies support tests."""
    protocol = json.loads(json.dumps(protocol)) if protocol is not None else json.loads(DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    _validate_protocol(protocol)
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("refusing to overwrite a nonempty study directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = ("src/pawm/models.py", "src/pawm/schema.py", "src/pawm/state_regularization.py",
        "src/pawm/candidate_expansion.py", "src/pawm/regularization_experiment.py",
        "src/pawm/selection_validation.py", "src/pawm/expansion_experiment.py",
        "src/pawm/robustness_evaluation.py", "src/pawm/confidence_regularization.py",
        "src/pawm/confidence_path.py", "src/pawm/tradeoff_mechanism.py", "experiments/run_tradeoff_mechanism.py")
    fit_count = math.prod(len(protocol[key]) for key in ("scenarios", "sample_sizes", "seeds"))
    metadata = dict(fitted_condition_count=fit_count,
        metrics_row_count=fit_count * len(protocol["reference_input_flips"]) * len(protocol["exposures"]),
        invariance_group_count=fit_count * len(protocol["exposures"]),
        ideal_check_count=math.prod(len(protocol[key]) for key in
                                   ("scenarios", "ideal_base_errors", "reference_input_flips", "exposures")),
        python_version=platform.python_version(),
        source_hash_normalization="UTF-8 text; CRLF and CR normalized to LF",
        source_sha256={name: hashlib.sha256((ROOT / name).read_text(encoding="utf-8").replace(
            "\r\n", "\n").replace("\r", "\n").encode()).hexdigest() for name in sources},
        selection_boundary="One base and all 15 channel/exposure points fixed before population evaluation",
        analytic_boundary="beta=u/delta is predetermined; ideal_lambda=2u never selects a fitted model",
        derived_mixture="(1-beta)*risk_clean+beta*risk_reference; Bayes floor h(0.1+0.8*u), evaluated after all fits",
        data_streams=protocol["data_streams"],
        summary_boundary="Across-seed means/SD and within-fit reference spreads; no bootstrap claims",
        paired_direction="reference b minus reference a; all three reference pairs at each same-fit exposure")
    for name, value in (("protocol", protocol), ("metadata", metadata)):
        (output_dir / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    rows = []
    for scenario in protocol["scenarios"]:
        essential = {FEATURE_NAMES[0]} if scenario == "single_signal" else set(FEATURE_NAMES[:2])
        for seed in protocol["seeds"]:
            full_train = generate_examples(scenario, max(protocol["sample_sizes"]), seed, protocol["data_streams"][0], 0.1)
            validation = generate_examples(scenario, protocol["validation_size"], seed, protocol["data_streams"][1], 0.1)
            for n_train in protocol["sample_sizes"]:
                bank = fit_training_candidates(full_train[:n_train], FEATURE_NAMES, DOMAINS, LABELS, alpha=1.0)
                selections, _ = freeze_selections(bank, validation, COEFFICIENTS, n_train)
                base = selections["regularized"]
                frozen = freeze_mechanism(base, validation, scenario, protocol)
                # No population evaluation occurs before the entire family is fixed.
                for item in frozen:
                    clean = exact_corrupted_risk(item["model"], scenario, 0.0, 0.1)["risk"]
                    reference = exact_corrupted_risk(item["model"], scenario, item["rho_ref"], 0.1)["risk"]
                    mixture = (1 - item["beta"]) * clean + item["beta"] * reference
                    bayes = binary_entropy(0.1 + 0.8 * item["u"])
                    rows.append(dict(scenario=scenario, n_train=n_train, seed=seed, eta=0.0,
                        features="|".join(base.features), complexity=base.complexity,
                        essential_retained=int(essential.issubset(base.features)),
                        **{key: value for key, value in item.items() if key != "model"},
                        risk_clean=clean, risk_reference=reference, mixture_risk=mixture,
                        mixture_bayes_risk=bayes, mixture_excess_risk=mixture - bayes))
        print(f"Finished {scenario} mechanism checks", flush=True)
    summary, spreads, spread_summary, paired, paired_summary = summarize(rows)
    for name, values in (("metrics", rows), ("summary", summary), ("invariance", spreads),
                         ("invariance_summary", spread_summary), ("paired_differences", paired),
                         ("paired_summary", paired_summary), ("ideal_checks", ideal_checks(protocol))):
        _write_csv(output_dir / f"{name}.csv", values)
    return metadata
