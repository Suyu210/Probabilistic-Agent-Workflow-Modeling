import csv
import json
import math
from itertools import product

import pytest

from pawm import expansion_experiment as study
from pawm.candidate_expansion import fit_training_candidates
from pawm.regularization_experiment import (
    COEFFICIENTS, DOMAINS, FEATURE_NAMES, LABELS, generate_examples, true_action_probability,
)
from pawm.selection_validation import population_examples


class KnownProbabilities:
    def __init__(self, conditional):
        self.conditional = conditional

    def predict_proba(self, example):
        bits = tuple(DOMAINS[name].index(getattr(example.state, name)) for name in FEATURE_NAMES)
        p1 = self.conditional(bits)
        return {LABELS[0]: 1 - p1, LABELS[1]: p1}


@pytest.mark.parametrize("scenario", ["single_signal", "interaction"])
def test_uniform_and_oracle_risks_match_exact_entropy_in_every_distribution(scenario):
    uniform = KnownProbabilities(lambda bits: 0.5)
    oracle = KnownProbabilities(lambda bits: true_action_probability(scenario, *bits[:2]))
    assert list(study.exact_risks(uniform, scenario).values()) == pytest.approx([math.log(2)] * 3)
    assert list(study.exact_risks(oracle, scenario).values()) == pytest.approx([study.binary_entropy(0.1)] * 3)


@pytest.mark.parametrize("scenario", ["single_signal", "interaction"])
def test_predictor_without_nuisance_dependence_is_distribution_invariant(scenario):
    model = KnownProbabilities(lambda bits: 0.65 if bits[0] ^ bits[1] else 0.2)
    risks = study.exact_risks(model, scenario)
    assert risks["risk_iid"] == pytest.approx(risks["risk_shift"])
    assert risks["risk_iid"] == pytest.approx(risks["risk_worst_group"])


def test_nuisance_bit_order_group_weights_and_worst_group_are_analytic():
    q = {(z1, z2, z3): 0.1 + 0.08 * (4 * z1 + 2 * z2 + z3)
         for z1, z2, z3 in product((0, 1), repeat=3)}
    model = KnownProbabilities(lambda bits: q[bits[2:]])
    weights = study.nuisance_group_weights()
    assert len(weights) == 8
    assert sum(weights.values()) == pytest.approx(1)
    assert weights[(0, 0, 0)] == pytest.approx(0.008)
    assert weights[(1, 1, 1)] == pytest.approx(0.512)
    assert weights[(1, 0, 0)] == pytest.approx(0.032)
    group_loss = {group: -0.5 * math.log(p * (1 - p)) for group, p in q.items()}
    for scenario in study.SCENARIOS:
        risks = study.exact_risks(model, scenario)
        assert risks["risk_iid"] == pytest.approx(sum(group_loss.values()) / 8)
        assert risks["risk_shift"] == pytest.approx(sum(weights[g] * loss for g, loss in group_loss.items()))
        assert risks["risk_worst_group"] == pytest.approx(max(group_loss.values()))
    with pytest.raises(ValueError):
        study.nuisance_group_weights(1.1)


def test_conditional_action_mechanism_does_not_change_with_nuisance_bits():
    for scenario in study.SCENARIOS:
        by_signals = {}
        for example, p1 in population_examples(scenario):
            bits = tuple(DOMAINS[name].index(getattr(example.state, name)) for name in FEATURE_NAMES)
            by_signals.setdefault(bits[:2], set()).add(p1)
        assert len(by_signals) == 4
        assert all(values == {true_action_probability(scenario, *bits)} for bits, values in by_signals.items())


def test_shifted_excess_is_bounded_by_density_ratio_for_nuisance_sensitive_model():
    model = KnownProbabilities(lambda bits: 0.08 + 0.07 * sum((i + 1) * b for i, b in enumerate(bits)) / 2)
    floor = study.binary_entropy(0.1)
    for scenario in study.SCENARIOS:
        risk = study.exact_risks(model, scenario)
        assert risk["risk_shift"] - floor <= 4.096 * (risk["risk_iid"] - floor) + 1e-12


def test_nested_shortlists_cannot_increase_oracle_restriction_cost():
    candidates = fit_training_candidates(generate_examples("interaction", 60, 201, "train"),
                                         FEATURE_NAMES, DOMAINS, LABELS)
    selections, shortlists = study.freeze_selections(candidates,
        generate_examples("interaction", 30, 201, "validation"), COEFFICIENTS, 60)
    sets = {method: {item.features for item in shortlist} for method, shortlist in shortlists.items()}
    assert sets["regularized"] <= sets["expanded_top2"] <= sets["validation_only"]
    risks = {item.features: study.exact_risks(item.model, "interaction") for item in candidates}
    diagnostic = study.selection_diagnostics(selections, shortlists, risks)
    assert diagnostic["expanded_top2"]["restriction_cost"] <= diagnostic["regularized"]["restriction_cost"]
    assert diagnostic["validation_only"]["restriction_cost"] == 0
    for method in study.SELECTORS:
        assert risks[selections[method].features]["risk_iid"] == pytest.approx(
            diagnostic[method]["full_oracle_risk"] + diagnostic[method]["restriction_cost"]
            + diagnostic[method]["selection_regret"])


def tiny_protocol():
    protocol = json.loads(study.DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    protocol.update(sample_sizes=[10, 20], validation_size=5, seeds=[200, 201])
    protocol["bootstrap"]["resamples"] = 50
    return protocol


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_tiny_study_is_deterministic_and_records_all_paired_outputs(tmp_path):
    protocol = tiny_protocol()
    first, second = tmp_path / "first", tmp_path / "second"
    metadata = study.run_study(first, protocol)
    study.run_study(second, protocol)
    assert metadata["condition_count"] == 8
    expected_counts = {"metrics": 40, "diagnostics": 24, "summary": 20,
                       "comparison": 8, "paired_differences": 16, "sample_efficiency": 10}
    for name, count in expected_counts.items():
        assert len(read_csv(first / f"{name}.csv")) == count
    assert json.loads((first / "protocol.json").read_text()) == protocol
    assert len(metadata["source_sha256"]) == 6
    assert all(len(digest) == 64 for digest in metadata["source_sha256"].values())
    assert all(not name.startswith(("C:", "/")) for name in metadata["source_sha256"])
    assert metadata["shifted_to_iid_density_ratio_upper_bound"] == pytest.approx(4.096)
    for artifact in first.iterdir():
        assert artifact.read_bytes() == (second / artifact.name).read_bytes()
    for row in read_csv(first / "metrics.csv"):
        if row["method"] in ("coarse", "fine"):
            assert row["shortlist_size"] == "1"
        if row["method"] == "validation_only":
            assert row["shortlist_size"] == "32"
    for row in read_csv(first / "comparison.csv"):
        assert float(row["risk_iid_difference_ci95_low"]) <= float(row["risk_iid_difference_ci95_high"])


def test_population_scorer_cannot_change_model_choices(tmp_path, monkeypatch):
    protocol = tiny_protocol()
    study.run_study(tmp_path / "real", protocol)
    monkeypatch.setattr(study, "exact_risks", lambda model, *args:
                        {field: 1 + float(len(model.features)) for field in study.RISK_FIELDS})
    study.run_study(tmp_path / "altered", protocol)
    fields = ("scenario", "n_train", "seed", "method", "features", "complexity", "validation_nll")
    choices = lambda path: [tuple(row[field] for field in fields) for row in read_csv(path / "metrics.csv")]
    assert choices(tmp_path / "real") == choices(tmp_path / "altered")


def test_sample_efficiency_requires_persistent_crossing_and_marks_censoring():
    floor = study.binary_entropy(0.1)
    rows = [dict(scenario="interaction", method=method, n_train=n, risk_iid_mean=floor + excess)
            for method, excesses in (("rebound", (0.008, 0.02, 0.005)),
                                    ("never", (0.03, 0.02, 0.015)),
                                    ("early", (0.005, 0.004, 0.003)))
            for n, excess in zip((50, 100, 300), excesses)]
    result = {row["method"]: row for row in study.summarize_sample_efficiency(rows)}
    assert result["rebound"]["first_persistent_n_train"] == 300
    assert result["early"]["first_persistent_n_train"] == 50
    assert result["never"]["first_persistent_n_train"] == ""
    assert result["never"]["status"] == "not_reached"


def test_frozen_design_uses_new_seeds_and_unchanged_model_specification():
    protocol = json.loads(study.DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    assert protocol["seeds"] == list(range(200, 230))
    assert set(protocol["seeds"]).isdisjoint(range(100, 130))
    assert protocol["sample_sizes"] == [50, 100, 300, 1000, 3000]
    assert protocol["validation_size"] == 100
    assert protocol["top_k"] == 2
    study._validate_protocol(protocol)
