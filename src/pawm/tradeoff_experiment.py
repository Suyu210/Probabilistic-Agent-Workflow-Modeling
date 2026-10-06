"""Fixed confidence paths: calibration preference beta versus environment gamma."""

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
from .confidence_path import build_path_cache, select_budget, solve_confidence_path
from .confidence_regularization import ShrunkModel, confidence_objective
from .expansion_experiment import binary_entropy, freeze_selections
from .regularization_experiment import COEFFICIENTS, DOMAINS, FEATURE_NAMES, LABELS, SCENARIOS, generate_examples
from .robustness_evaluation import corrupt_training_labels, effective_flip_probability, exact_corrupted_risk

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "research/state_regularization/tradeoff_protocol.json"
BETAS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
RISK_FIELDS = ("risk_clean", "risk_0p1", "risk_reference", "risk_0p3")
CONDITION = ("scenario", "n_train", "eta")


def beta_method(beta):
    return f"beta_{beta:g}"


def _validate_protocol(protocol):
    for field in ("sample_sizes", "seeds"):
        values = protocol[field]
        minimum = 0 if field == "seeds" else 1
        if not values or len(set(values)) != len(values) or any(type(v) is not int or v < minimum for v in values):
            raise ValueError(f"{field} must contain distinct integers >= {minimum}")
    scenarios = protocol["scenarios"]
    if not scenarios or len(set(scenarios)) != len(scenarios) or any(s not in SCENARIOS for s in scenarios):
        raise ValueError("Unsupported or repeated scenario")
    if type(protocol["validation_size"]) is not int or protocol["validation_size"] < 1:
        raise ValueError("validation_size must be positive")
    eta = protocol["training_label_corruption"]
    if not eta or len(set(eta)) != len(eta) or any(v not in (0.0, 0.2) for v in eta):
        raise ValueError("Unsupported training corruption")
    confidence = protocol["confidence"]
    if (tuple(protocol["beta_grid"]) != BETAS
            or protocol["deployment_signal_corruption"] != [0.0, 0.1, 0.2, 0.3]
            or protocol["environment_mix_grid"] != [0.0, 0.25, 0.5, 0.75, 1.0]
            or protocol["alpha"] != 1.0 or protocol["base_flip_probability"] != 0.1
            or tuple(protocol["coefficient_grid"]) != COEFFICIENTS
            or confidence != dict(reference_input_flip=0.2, lambda_tolerance=1e-6, max_bisections=30)
            or protocol["budget_rule"]["clean_nll_budget"] != 0.01):
        raise ValueError("Specification differs from the frozen tradeoff study")
    for field in ("resamples", "seed"):
        value = protocol["bootstrap"][field]
        if type(value) is not int or value < (1 if field == "resamples" else 0):
            raise ValueError("Invalid bootstrap setting")


def freeze_path(base, validation, protocol):
    """Return all six choices plus budget and original model without population input."""
    options = protocol["confidence"]
    cache = build_path_cache(base.model, validation, options["reference_input_flip"])
    path = solve_confidence_path(cache, protocol["beta_grid"],
        tolerance=options["lambda_tolerance"], max_bisections=options["max_bisections"])
    budget = select_budget(path, protocol["budget_rule"]["clean_nll_budget"])
    items = []
    for method, point in [(beta_method(p.beta), p) for p in path] + [("budget", budget)]:
        items.append(dict(method=method, beta=point.beta, shrinkage=point.shrinkage,
            solver_iterations=point.iterations, bracket_width=point.bracket_width,
            validation_clean=point.clean_objective, validation_reference=point.reference_objective,
            validation_clean_cost=point.clean_objective - path[0].clean_objective,
            model=ShrunkModel(base.model, point.shrinkage)))
    clean = tuple(zip(cache.probabilities, cache.clean_weights))
    reference = tuple(zip(cache.probabilities, cache.perturbed_weights))
    original_clean = confidence_objective(clean, cache.n_labels, 0.0)
    items.append(dict(method="unshrunk", beta="", shrinkage=0.0, solver_iterations=0,
        bracket_width=0.0, validation_clean=original_clean,
        validation_reference=confidence_objective(reference, cache.n_labels, 0.0),
        validation_clean_cost=original_clean - path[0].clean_objective, model=base.model))
    return items


def make_mixtures(rows, protocol):
    mixed = []
    for row in rows:
        reference_error = effective_flip_probability(row["scenario"], 0.2, 0.1)
        for gamma in protocol["environment_mix_grid"]:
            risk = (1 - gamma) * row["risk_clean"] + gamma * row["risk_reference"]
            floor = binary_entropy((1 - gamma) * 0.1 + gamma * reference_error)
            mixed.append({**{k: row[k] for k in (*CONDITION, "seed", "method", "beta", "shrinkage")},
                "gamma": gamma, "risk": risk, "bayes_risk": floor, "excess_risk": risk - floor})
    return mixed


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


def summarize(rows, protocol, mixture=False):
    cells = CONDITION + (("gamma",) if mixture else ())
    fields = ("risk", "excess_risk") if mixture else RISK_FIELDS
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in (*cells, "method"))].append(row)
    summary = [dict(zip((*cells, "method"), key), n_replicates=len(values),
        **_moments(values, (*fields, "shrinkage"))) for key, values in sorted(groups.items())]
    index = {tuple(row[k] for k in (*cells, "seed", "method")): row for row in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate predictor records")
    paired = []
    for key, row in sorted(index.items()):
        for control in ("beta_0.5", "unshrunk"):
            if row["method"] == control:
                continue
            other = index[key[:-1] + (control,)]
            paired.append(dict(zip((*cells, "seed"), key[:-1]), method=row["method"], control=control,
                **{f + "_difference": row[f] - other[f] for f in fields}))
    groups = defaultdict(list)
    for row in paired:
        groups[tuple(row[k] for k in (*cells, "method", "control"))].append(row)
    comparison = []
    for key, values in sorted(groups.items()):
        digest = hashlib.sha256(f"{protocol['bootstrap']['seed']}|{mixture}|{key}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest, "big"))
        indices = rng.integers(len(values), size=(protocol["bootstrap"]["resamples"], len(values)))
        entry = dict(zip((*cells, "method", "control"), key), n_replicates=len(values))
        for f in fields:
            name = f + "_difference"
            array = np.array([row[name] for row in values])
            low, high = np.percentile(array[indices].mean(axis=1), [2.5, 97.5])
            entry.update({name + "_mean": float(array.mean()),
                          name + "_ci95_low": float(low), name + "_ci95_high": float(high)})
        comparison.append(entry)
    return summary, paired, comparison


def path_diagnostics(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["method"].startswith("beta_"):
            groups[tuple(row[k] for k in (*CONDITION, "seed"))].append(row)
    result = []
    for key, values in sorted(groups.items()):
        values.sort(key=lambda r: r["beta"])
        pairs = list(zip(values, values[1:]))
        direction = np.sign(values[-1]["shrinkage"] - values[0]["shrinkage"])
        result.append(dict(zip((*CONDITION, "seed"), key),
            empirical_clean_decreases=sum(b["validation_clean"] < a["validation_clean"] - 1e-8 for a, b in pairs),
            empirical_reference_increases=sum(b["validation_reference"] > a["validation_reference"] + 1e-8 for a, b in pairs),
            lambda_direction=int(direction),
            lambda_reversals=sum(direction * (b["shrinkage"] - a["shrinkage"]) < -2e-6 for a, b in pairs),
            population_clean_decreases=sum(b["risk_clean"] < a["risk_clean"] - 1e-10 for a, b in pairs),
            population_reference_increases=sum(b["risk_reference"] > a["risk_reference"] + 1e-10 for a, b in pairs)))
    return result


def run_study(output_dir, protocol=None):
    protocol = json.loads(json.dumps(protocol)) if protocol is not None else json.loads(DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    _validate_protocol(protocol)
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Refusing to overwrite a nonempty study directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    fit_count = math.prod(len(protocol[f]) for f in ("scenarios", "sample_sizes", "seeds", "training_label_corruption"))
    sources = ("src/pawm/models.py", "src/pawm/schema.py", "src/pawm/state_regularization.py",
        "src/pawm/candidate_expansion.py", "src/pawm/regularization_experiment.py",
        "src/pawm/selection_validation.py", "src/pawm/expansion_experiment.py",
        "src/pawm/robustness_evaluation.py", "src/pawm/confidence_regularization.py",
        "src/pawm/confidence_path.py", "src/pawm/tradeoff_experiment.py", "experiments/run_tradeoff.py")
    metadata = dict(fitted_condition_count=fit_count, metrics_row_count=fit_count * 8,
        mixture_metrics_row_count=fit_count * 8 * len(protocol["environment_mix_grid"]),
        deployment_risks_per_metrics_row=4, python_version=platform.python_version(), numpy_version=np.__version__,
        source_hash_normalization="UTF-8 text; CRLF and CR normalized to LF",
        source_sha256={name: hashlib.sha256((ROOT / name).read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n").encode()).hexdigest() for name in sources},
        data_streams=["tradeoff_train", "tradeoff_validation"],
        selection_boundary="State, all beta-path solutions and empirical budget choice frozen before population evaluation",
        budget_boundary="0.01 budget constrains validation NLL relative to beta=0 calibration; no population budget guarantee",
        environment_boundary="beta is calibration preference; gamma is evaluation mixture, varied independently",
        validation_boundary="One set of 100 records reused sequentially; four-mask augmentation is an empirical expectation",
        interval_scope="Pointwise paired-seed percentile intervals", timing_boundary="Statistical batch is not timing evidence")
    for name, content in (("protocol", protocol), ("metadata", metadata)):
        (output_dir / f"{name}.json").write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    rows = []
    for scenario in protocol["scenarios"]:
        essential = {FEATURE_NAMES[0]} if scenario == "single_signal" else set(FEATURE_NAMES[:2])
        for seed in protocol["seeds"]:
            full_train = generate_examples(scenario, max(protocol["sample_sizes"]), seed, "tradeoff_train", 0.1)
            validation = generate_examples(scenario, protocol["validation_size"], seed, "tradeoff_validation", 0.1)
            for eta in protocol["training_label_corruption"]:
                train = corrupt_training_labels(full_train, scenario, seed, eta)
                for n in protocol["sample_sizes"]:
                    candidates = fit_training_candidates(train[:n], FEATURE_NAMES, DOMAINS, LABELS, alpha=1.0)
                    selections, _ = freeze_selections(candidates, validation, COEFFICIENTS, n)
                    base = selections["regularized"]
                    frozen = freeze_path(base, validation, protocol)
                    # The complete beta path and budget choice are fixed before revealing any risks.
                    for item in frozen:
                        risks = {field: exact_corrupted_risk(item["model"], scenario, rho, 0.1)["risk"]
                                 for field, rho in zip(RISK_FIELDS, protocol["deployment_signal_corruption"])}
                        rows.append(dict(scenario=scenario, n_train=n, eta=eta, seed=seed,
                            features="|".join(base.features), complexity=base.complexity,
                            essential_retained=int(essential.issubset(base.features)),
                            **{k: v for k, v in item.items() if k != "model"}, **risks))
        print(f"Finished {scenario} confidence paths", flush=True)
    for prefix, values, mixture in (("", rows, False), ("mixture_", make_mixtures(rows, protocol), True)):
        summary, paired, comparison = summarize(values, protocol, mixture)
        for name, content in (("metrics", values), ("summary", summary), ("paired_differences", paired), ("comparison", comparison)):
            _write_csv(output_dir / f"{prefix}{name}.csv", content)
    _write_csv(output_dir / "path_diagnostics.csv", path_diagnostics(rows))
    return metadata
