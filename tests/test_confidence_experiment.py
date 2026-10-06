import csv
import json
from collections import defaultdict

import pytest

from pawm import confidence_experiment as study
from pawm.candidate_expansion import fit_training_candidates
from pawm.expansion_experiment import freeze_selections
from pawm.regularization_experiment import COEFFICIENTS, DOMAINS, FEATURE_NAMES, LABELS, generate_examples


def tiny_protocol():
    protocol = json.loads(study.DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    protocol.update(sample_sizes=[10, 20], validation_size=5, seeds=[400, 401],
                    training_label_corruption=[0.0, 0.2])
    protocol["bootstrap"]["resamples"] = 50
    return protocol


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_calibration_preserves_the_same_fitted_base_and_uses_one_shared_scalar():
    train = generate_examples("interaction", 100, 400, "confidence_train")
    validation = generate_examples("interaction", 10, 400, "confidence_validation")
    candidates = fit_training_candidates(train, FEATURE_NAMES, DOMAINS, LABELS)
    selections, _ = freeze_selections(candidates, validation, COEFFICIENTS, 100)
    before = {method: [base.model.predict_proba(example) for example in validation]
              for method, base in selections.items()}
    calibrated = study.calibrate_selections(selections, validation, tiny_protocol()["confidence"])
    assert set(calibrated) == set(study.METHODS)
    for item in calibrated.values():
        base = selections[item["base_method"]]
        assert item["base"] is base
        assert [base.model.predict_proba(example) for example in validation] == before[item["base_method"]]
        lam = item["shrinkage"]
        for example in validation:
            raw, shrunk = base.model.predict_proba(example), item["model"].predict_proba(example)
            assert shrunk == pytest.approx({label: (1 - lam) * raw[label] + lam / 2 for label in LABELS})
    assert calibrated["regularized_clean"]["validation_objective"] <= selections["regularized"].validation_nll + 1e-10


def test_mixture_uses_fixed_endpoints_and_not_the_midpoint_risk():
    rows = [dict(scenario="single_signal", n_train=100, seed=400, eta=0.0, method="regularized",
                 rho=rho, features="x1", shrinkage=0.0, validation_objective=0.4,
                 risk=risk, excess_risk=risk - floor, bayes_risk=floor)
            for rho, risk, floor in ((0.0, 1.0, 0.3), (0.1, 8.0, 0.4), (0.2, 3.0, 0.5))]
    mixed = study.mixture_metrics(rows)[0]
    assert mixed["mixture_risk"] == pytest.approx(2.0)
    assert mixed["mixture_bayes_risk"] == pytest.approx(study.binary_entropy(0.18))
    assert mixed["mixture_excess_risk"] == pytest.approx(2 - study.binary_entropy(0.18))
    assert "rho" not in mixed and mixed["clean_risk"] == 1.0 and mixed["reference_risk"] == 3.0
    altered = [dict(row) for row in rows]
    altered[-1]["shrinkage"] = 0.2
    with pytest.raises(ArithmeticError, match="same frozen predictor"):
        study.mixture_metrics(altered)


@pytest.mark.parametrize("scenario,p_reference,p_mixture", [
    ("single_signal", 0.26, 0.18), ("interaction", 0.356, 0.228),
])
def test_mixture_floor_is_unknown_channel_entropy_not_average_channel_entropy(scenario, p_reference, p_mixture):
    rows = [dict(scenario=scenario, n_train=100, seed=400, eta=0.0, method="regularized",
                 rho=rho, features="x1", shrinkage=0.0, validation_objective=0.4,
                 risk=1.0, excess_risk=1.0 - study.binary_entropy(p), bayes_risk=study.binary_entropy(p))
            for rho, p in ((0.0, 0.1), (0.2, p_reference))]
    mixed = study.mixture_metrics(rows)[0]
    assert mixed["mixture_bayes_risk"] == pytest.approx(study.binary_entropy(p_mixture))
    assert mixed["mixture_bayes_risk"] > 0.5 * (study.binary_entropy(0.1) + study.binary_entropy(p_reference))


def test_tiny_study_is_deterministic_and_records_deployment_and_mixture_counts(tmp_path):
    protocol = tiny_protocol()
    first, second = tmp_path / "first", tmp_path / "second"
    metadata = study.run_study(first, protocol)
    study.run_study(second, protocol)
    assert metadata["fitted_condition_count"] == 16
    assert metadata["metrics_row_count"] == 336
    assert metadata["mixture_metrics_row_count"] == 112
    counts = dict(metrics=336, summary=168, comparison=96, paired_differences=192,
                  mixture_metrics=112, mixture_summary=56, mixture_comparison=32,
                  mixture_paired_differences=64)
    for name, count in counts.items():
        assert len(read_csv(first / f"{name}.csv")) == count
    assert json.loads((first / "protocol.json").read_text()) == protocol
    assert len(metadata["source_sha256"]) == 11
    for artifact in first.iterdir():
        assert artifact.read_bytes() == (second / artifact.name).read_bytes()
    comparisons = {row["comparison"] for row in read_csv(first / "mixture_comparison.csv")}
    assert comparisons == {f"regularized_robust_minus_{method}" for method in study.COMPARATORS}


def test_deployment_levels_preserve_features_and_confidence_and_pair_mixtures(tmp_path):
    study.run_study(tmp_path, tiny_protocol())
    rows = read_csv(tmp_path / "metrics.csv")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[f] for f in ("scenario", "n_train", "seed", "eta", "method"))].append(row)
    for values in groups.values():
        assert len(values) == 3
        fields = ("features", "shrinkage", "solver_iterations", "validation_objective")
        assert len({tuple(row[f] for f in fields) for row in values}) == 1
        assert all(float(row["risk"]) - float(row["bayes_risk"]) == pytest.approx(float(row["excess_risk"]))
                   for row in values)
    for row in read_csv(tmp_path / "mixture_metrics.csv"):
        assert float(row["mixture_risk"]) == pytest.approx(0.5 * (float(row["clean_risk"]) + float(row["reference_risk"])))
        assert float(row["mixture_excess_risk"]) >= -1e-12


def test_population_truth_cannot_change_representation_or_shrinkage(tmp_path, monkeypatch):
    protocol = tiny_protocol()
    study.run_study(tmp_path / "real", protocol)
    monkeypatch.setattr(study, "exact_corrupted_risk", lambda model, scenario, rho, *args:
                        dict(risk=2 + rho, excess_risk=1 + rho, bayes_risk=1))
    study.run_study(tmp_path / "altered", protocol)
    fields = ("scenario", "n_train", "seed", "eta", "rho", "method", "features", "shrinkage",
              "solver_iterations", "validation_objective")
    choices = lambda path: [tuple(row[field] for field in fields) for row in read_csv(path / "metrics.csv")]
    assert choices(tmp_path / "real") == choices(tmp_path / "altered")


def test_frozen_protocol_has_new_seeds_and_precommitted_mixture():
    protocol = json.loads(study.DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    assert protocol["seeds"] == list(range(400, 430))
    assert protocol["bootstrap"]["seed"] == 20261009
    assert protocol["confidence"]["robust_mix_weight"] == 0.5
    assert protocol["confidence"]["reference_input_flip"] == 0.2
    assert "expanded_top2" not in protocol["methods"]
    study._validate_protocol(protocol)
    protocol["deployment_signal_corruption"] = [0.0, 0.1]
    with pytest.raises(ValueError, match="endpoints"):
        study._validate_protocol(protocol)
