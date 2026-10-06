"""Frozen comparison of state selection and scalar confidence regularization.

State and confidence choices reuse one finite validation sample sequentially.
They do not use population probabilities. Every confidence parameter is frozen
before any deployment channel is evaluated. Shared candidate banks support a
statistical batch analysis, not an operational runtime measurement.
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
from .confidence_regularization import ShrunkModel, build_confidence_cache, solve_shrinkage
from .expansion_experiment import binary_entropy, freeze_selections
from .regularization_experiment import (
    COEFFICIENTS, DOMAINS, FEATURE_NAMES, LABELS, SCENARIOS, generate_examples,
)
from .robustness_evaluation import corrupt_training_labels, effective_flip_probability, exact_corrupted_risk


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "research/state_regularization/confidence_protocol.json"
METHODS = ("fine", "fine_robust", "regularized", "regularized_clean", "regularized_robust",
           "validation_only", "validation_robust")
PRIMARY_METHOD = "regularized_robust"
COMPARATORS = ("regularized", "regularized_clean", "fine_robust", "validation_robust")
STRUCTURAL_FIELDS = ("complexity", "observed_states", "essential_retained", "exact_feature_recovery",
                     "shrinkage", "lambda_is_one", "solver_iterations", "bracket_width",
                     "validation_objective", "confidence_parameters")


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
    eta = protocol["training_label_corruption"]
    rho = protocol["deployment_signal_corruption"]
    if not eta or len(set(eta)) != len(eta) or any(value not in (0.0, 0.1, 0.2) for value in eta):
        raise ValueError("training corruption must use distinct frozen levels")
    if (not rho or len(set(rho)) != len(rho) or not {0.0, 0.2}.issubset(rho)
            or any(value not in (0.0, 0.1, 0.2) for value in rho)):
        raise ValueError("deployment corruption must include clean and reference mixture endpoints")
    confidence = protocol["confidence"]
    if (protocol["alpha"] != 1.0 or protocol["base_flip_probability"] != 0.1
            or tuple(protocol["coefficient_grid"]) != COEFFICIENTS
            or tuple(protocol["methods"]) != METHODS or protocol["primary_method"] != PRIMARY_METHOD
            or tuple(protocol["primary_comparators"]) != COMPARATORS
            or confidence["robust_mix_weight"] != 0.5 or confidence["reference_input_flip"] != 0.2
            or confidence["lambda_tolerance"] != 1e-6 or confidence["max_bisections"] != 30):
        raise ValueError("Model specification must match the frozen confidence study")
    bootstrap = protocol["bootstrap"]
    if type(bootstrap["resamples"]) is not int or bootstrap["resamples"] < 1:
        raise ValueError("bootstrap resamples must be a positive integer")
    if type(bootstrap["seed"]) is not int or bootstrap["seed"] < 0:
        raise ValueError("bootstrap seed must be a nonnegative integer")


def calibrate_selections(selections, validation, confidence):
    """Freeze four scalar fits without replacing or refitting any base model."""
    calibrated = {}
    for method in ("fine", "regularized", "validation_only"):
        base = selections[method]
        calibrated[method] = dict(base=base, base_method=method, model=base.model, shrinkage=0.0,
            lambda_is_one=0, solver_iterations=0, bracket_width=0.0,
            validation_objective=base.validation_nll, confidence_mix_weight=0.0,
            confidence_parameters=0)
    for method, base_method, mix_weight in (
            ("regularized_clean", "regularized", 0.0),
            ("regularized_robust", "regularized", confidence["robust_mix_weight"]),
            ("fine_robust", "fine", confidence["robust_mix_weight"]),
            ("validation_robust", "validation_only", confidence["robust_mix_weight"])):
        base = selections[base_method]
        cache = build_confidence_cache(base.model, validation, mix_weight,
                                       confidence["reference_input_flip"])
        solution = solve_shrinkage(cache, len(LABELS), tolerance=confidence["lambda_tolerance"],
                                  max_bisections=confidence["max_bisections"])
        calibrated[method] = dict(base=base, base_method=base_method,
            model=ShrunkModel(base.model, solution.shrinkage), shrinkage=solution.shrinkage,
            lambda_is_one=int(solution.shrinkage == 1.0), solver_iterations=solution.iterations,
            bracket_width=solution.bracket_width, validation_objective=solution.objective,
            confidence_mix_weight=mix_weight, confidence_parameters=1)
    return calibrated


def mixture_metrics(metrics, mix_weight=0.5, reference_input_flip=0.2, base_flip_probability=0.1):
    """Mix endpoint risks; the predictor does not observe channel identity.

    Its Bayes floor is entropy of the mixed conditional action probability,
    not a weighted mean of channel-specific entropies.
    """
    if not 0 <= mix_weight <= 1:
        raise ValueError("mix_weight must lie in [0, 1]")
    key_fields = ("scenario", "n_train", "seed", "eta", "method")
    index = {tuple(row[field] for field in (*key_fields, "rho")): row for row in metrics}
    if len(index) != len(metrics):
        raise ValueError("Deployment records must have unique condition/method/rho keys")
    result = []
    for key, clean in sorted(index.items()):
        if key[-1] != 0.0:
            continue
        reference = index[key[:-1] + (reference_input_flip,)]
        for field in ("features", "shrinkage", "validation_objective"):
            if clean[field] != reference[field]:
                raise ArithmeticError("Mixture endpoints must evaluate the same frozen predictor")
        row = {field: value for field, value in clean.items()
               if field not in ("rho", "risk", "excess_risk", "bayes_risk")}
        mixed_probability = (1 - mix_weight) * base_flip_probability + mix_weight * effective_flip_probability(
            clean["scenario"], reference_input_flip, base_flip_probability)
        mixed_risk = (1 - mix_weight) * clean["risk"] + mix_weight * reference["risk"]
        bayes_risk = binary_entropy(mixed_probability)
        row.update(clean_risk=clean["risk"], reference_risk=reference["risk"], mixture_risk=mixed_risk,
                   mixture_excess_risk=mixed_risk - bayes_risk, mixture_bayes_risk=bayes_risk)
        result.append(row)
    return result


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


def summarize_results(rows, protocol, *, mixture=False):
    """Paired cell summaries for deployment risks or the fixed primary mixture."""
    cell_fields = ("scenario", "n_train", "eta") + (() if mixture else ("rho",))
    risk_fields = (("mixture_risk", "mixture_excess_risk", "mixture_bayes_risk", "clean_risk", "reference_risk")
                   if mixture else ("risk", "excess_risk", "bayes_risk"))
    risk_field = "mixture_risk" if mixture else "risk"
    paired_fields = (("mixture_risk", "mixture_excess_risk", "clean_risk", "reference_risk")
                     if mixture else ("risk", "excess_risk")) + ("complexity", "shrinkage")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in (*cell_fields, "method"))].append(row)
    summary = [dict(zip((*cell_fields, "method"), key), n_replicates=len(values),
                    **_moments(values, (*risk_fields, *STRUCTURAL_FIELDS)),
                    **{risk_field + "_p90": float(np.percentile([row[risk_field] for row in values], 90))})
               for key, values in sorted(groups.items())]
    index = {tuple(row[field] for field in (*cell_fields, "seed", "method")): row for row in rows}
    paired = []
    for key, primary in sorted(index.items()):
        if key[-1] != PRIMARY_METHOD:
            continue
        for comparator in COMPARATORS:
            other = index[key[:-1] + (comparator,)]
            paired.append(dict(zip((*cell_fields, "seed"), key[:-1]),
                comparison=f"{PRIMARY_METHOD}_minus_{comparator}",
                **{field + "_difference": primary[field] - other[field] for field in paired_fields}))
    paired_groups = defaultdict(list)
    for row in paired:
        paired_groups[tuple(row[field] for field in (*cell_fields, "comparison"))].append(row)
    comparison = []
    for key, values in sorted(paired_groups.items()):
        digest = hashlib.sha256(f"{protocol['bootstrap']['seed']}|{mixture}|{key}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest, "big"))
        indices = rng.integers(len(values), size=(protocol["bootstrap"]["resamples"], len(values)))
        fields = tuple(field + "_difference" for field in paired_fields)
        entry = dict(zip((*cell_fields, "comparison"), key), n_replicates=len(values),
                     **_moments(values, fields))
        for field in fields:
            array = np.array([row[field] for row in values])
            low, high = np.percentile(array[indices].mean(axis=1), [2.5, 97.5])
            entry.update({field + "_ci95_low": float(low), field + "_ci95_high": float(high)})
        comparison.append(entry)
    return summary, paired, comparison


def run_study(output_dir: str | Path, protocol: dict | None = None) -> dict:
    """Run the frozen seven-method design; tiny copies support local tests."""
    if protocol is None:
        protocol = json.loads(DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    protocol = json.loads(json.dumps(protocol))
    _validate_protocol(protocol)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = ("src/pawm/models.py", "src/pawm/schema.py", "src/pawm/state_regularization.py",
               "src/pawm/candidate_expansion.py", "src/pawm/regularization_experiment.py",
               "src/pawm/selection_validation.py", "src/pawm/expansion_experiment.py",
               "src/pawm/robustness_evaluation.py", "src/pawm/confidence_regularization.py",
               "src/pawm/confidence_experiment.py", "experiments/run_confidence.py")
    fit_count = math.prod(len(protocol[field]) for field in
                         ("scenarios", "sample_sizes", "seeds", "training_label_corruption"))
    metadata = dict(fitted_condition_count=fit_count,
        evaluated_condition_count=fit_count * len(protocol["deployment_signal_corruption"]),
        metrics_row_count=fit_count * len(protocol["deployment_signal_corruption"]) * len(METHODS),
        mixture_metrics_row_count=fit_count * len(METHODS),
        python_version=platform.python_version(), numpy_version=np.__version__,
        source_hash_normalization="UTF-8 source text with CRLF and CR normalized to LF",
        source_sha256={name: hashlib.sha256((ROOT / name).read_text(encoding="utf-8")
                       .replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")).hexdigest()
                       for name in sources},
        data_streams=["confidence_train", "confidence_validation"],
        selection_boundary="All base representations and all confidence parameters frozen before deployment risks",
        validation_budget="State and confidence selection reuse the same validation records sequentially",
        augmentation_boundary="Weighted empirical masks, not additional independent validation observations",
        confidence_objective="Method-specific mix; base and clean use beta=0, robust methods beta=0.5",
        complexity_boundary="complexity counts base parameters; confidence_parameters separately records one fitted scalar",
        mixture_weights={"rho_0": 1 - protocol["confidence"]["robust_mix_weight"],
                         "rho_0.2": protocol["confidence"]["robust_mix_weight"]},
        mixture_excess_reference="Entropy of mixed conditional error; channel identity is not observed",
        interval_scope="Pointwise paired-seed percentile intervals, no multiple-comparison adjustment",
        runtime_boundary="Shared fitted banks and validation scores; batch results are not timing evidence")
    for name, content in (("protocol", protocol), ("metadata", metadata)):
        (output_dir / f"{name}.json").write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    metrics = []
    for scenario in protocol["scenarios"]:
        essential = {FEATURE_NAMES[0]} if scenario == "single_signal" else set(FEATURE_NAMES[:2])
        for seed in protocol["seeds"]:
            full_train = generate_examples(scenario, max(protocol["sample_sizes"]), seed,
                                           "confidence_train", protocol["base_flip_probability"])
            validation = generate_examples(scenario, protocol["validation_size"], seed,
                                           "confidence_validation", protocol["base_flip_probability"])
            for eta in protocol["training_label_corruption"]:
                train = corrupt_training_labels(full_train, scenario, seed, eta)
                for n_train in protocol["sample_sizes"]:
                    candidates = fit_training_candidates(train[:n_train], FEATURE_NAMES, DOMAINS, LABELS,
                                                         alpha=protocol["alpha"])
                    selections, _ = freeze_selections(candidates, validation, protocol["coefficient_grid"], n_train)
                    calibrated = calibrate_selections(selections, validation, protocol["confidence"])
                    # All seven predictors are fixed; rho changes evaluation only.
                    for rho in protocol["deployment_signal_corruption"]:
                        for method in METHODS:
                            item = calibrated[method]
                            base = item["base"]
                            scores = exact_corrupted_risk(item["model"], scenario, rho,
                                                          protocol["base_flip_probability"])
                            metrics.append(dict(scenario=scenario, n_train=n_train, seed=seed,
                                eta=eta, rho=rho, method=method, base_method=item["base_method"],
                                features="|".join(base.features), complexity=base.complexity,
                                observed_states=len(base.model.counts_by_state),
                                essential_retained=int(essential.issubset(base.features)),
                                exact_feature_recovery=int(essential == set(base.features)),
                                validation_nll=base.validation_nll,
                                **{field: value for field, value in item.items()
                                   if field not in ("base", "model", "base_method")}, **scores))
    mixed = mixture_metrics(metrics, protocol["confidence"]["robust_mix_weight"],
                            protocol["confidence"]["reference_input_flip"], protocol["base_flip_probability"])
    for prefix, rows, is_mixture in (("", metrics, False), ("mixture_", mixed, True)):
        summary, paired, comparison = summarize_results(rows, protocol, mixture=is_mixture)
        for name, values in (("metrics", rows), ("summary", summary),
                             ("paired_differences", paired), ("comparison", comparison)):
            _write_csv(output_dir / f"{prefix}{name}.csv", values)
    return metadata
