import csv
import json
import math

import pytest

from pawm import selection_validation as study
from pawm.regularization_experiment import COEFFICIENTS, DOMAINS, FEATURE_NAMES, LABELS, generate_examples
from pawm.state_regularization import choose_penalized, fit_candidates


class KnownProbabilities:
    def __init__(self, conditional):
        self.conditional = conditional

    def predict_proba(self, example):
        x1 = DOMAINS[FEATURE_NAMES[0]].index(example.state.previous_tool_type)
        x2 = DOMAINS[FEATURE_NAMES[1]].index(example.state.evidence_flag)
        p1 = self.conditional(x1, x2)
        return {LABELS[0]: 1 - p1, LABELS[1]: p1}


@pytest.mark.parametrize("scenario", ["single_signal", "interaction"])
def test_exact_risk_matches_uniform_loss_and_true_conditional_entropy(scenario):
    uniform = KnownProbabilities(lambda x1, x2: 0.5)
    truth = KnownProbabilities(lambda x1, x2: 0.9 if (x1 if scenario == "single_signal" else x1 ^ x2) else 0.1)
    assert study.exact_population_risk(uniform, scenario) == pytest.approx(math.log(2))
    entropy = -0.1 * math.log(0.1) - 0.9 * math.log(0.9)
    assert study.exact_population_risk(truth, scenario) == pytest.approx(entropy)
    contexts = list(study.population_examples(scenario))
    assert len({example.state for example, _ in contexts}) == 32


def test_x1_only_confident_model_on_xor_has_analytic_cross_entropy():
    model = KnownProbabilities(lambda x1, x2: 0.9 if x1 else 0.1)
    assert study.exact_population_risk(model, "interaction") == pytest.approx(-0.5 * math.log(0.09))


def candidates():
    return fit_candidates(generate_examples("interaction", 100, 101, "train"),
                          generate_examples("interaction", 20, 101, "validation"),
                          FEATURE_NAMES, DOMAINS, LABELS)


def test_penalty_path_complexity_never_increases_and_decomposition_is_exact():
    fits = candidates()
    complexities = [choose_penalized(fits, coefficient, 100).complexity for coefficient in COEFFICIENTS]
    assert complexities == sorted(complexities, reverse=True)
    selections, _, shortlist = study.freeze_selections(fits, COEFFICIENTS, 100)
    risks = {candidate.features: study.exact_population_risk(candidate.model, "interaction") for candidate in fits}
    diagnostic = study.selection_diagnostics(selections, shortlist, risks)
    assert diagnostic["decomposition_residual"] == pytest.approx(0, abs=1e-12)
    assert diagnostic["risk_difference"] == pytest.approx(
        diagnostic["restriction_cost"] + diagnostic["regularized_selection_regret"]
        - diagnostic["validation_selection_regret"])
    for field in ("restriction_cost", "regularized_selection_regret", "validation_selection_regret"):
        assert diagnostic[field] >= -1e-12
    assert 1 <= diagnostic["shortlist_size"] <= 6


def tiny_protocol():
    protocol = json.loads(study.DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    protocol.update(sample_sizes=[20], validation_sizes=[5, 10], seeds=[100, 101])
    protocol["bootstrap"]["resamples"] = 100
    return protocol


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_tiny_study_is_deterministic_records_provenance_and_four_methods(tmp_path):
    protocol = tiny_protocol()
    first, second = tmp_path / "first", tmp_path / "second"
    metadata = study.run_study(first, protocol)
    study.run_study(second, protocol)
    assert metadata["condition_count"] == 8
    assert len(read_csv(first / "metrics.csv")) == 32
    assert len(read_csv(first / "diagnostics.csv")) == 8
    assert len(read_csv(first / "comparison.csv")) == 4
    assert {row["method"] for row in read_csv(first / "metrics.csv")} == set(study.METHODS)
    assert all(row["n_replicates"] == "2" for row in read_csv(first / "comparison.csv"))
    assert json.loads((first / "protocol.json").read_text()) == protocol
    assert len(metadata["source_sha256"]) == 4
    assert all(len(digest) == 64 for digest in metadata["source_sha256"].values())
    assert all(not name.startswith(("C:", "/")) for name in metadata["source_sha256"])
    for artifact in first.iterdir():
        assert artifact.read_bytes() == (second / artifact.name).read_bytes()


def test_population_scorer_cannot_change_features_or_coefficients(tmp_path, monkeypatch):
    protocol = tiny_protocol()
    study.run_study(tmp_path / "real", protocol)
    monkeypatch.setattr(study, "exact_population_risk", lambda model, scenario: float(len(model.features)))
    study.run_study(tmp_path / "altered", protocol)
    choices = lambda path: [(row["scenario"], row["seed"], row["n_validation"], row["method"],
                             row["features"], row["coefficient"], row["validation_nll"])
                            for row in read_csv(path / "metrics.csv")]
    assert choices(tmp_path / "real") == choices(tmp_path / "altered")


def test_frozen_design_uses_new_seeds_and_keeps_pilot_model_specification():
    protocol = json.loads(study.DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    assert protocol["seeds"] == list(range(100, 130))
    assert set(protocol["seeds"]).isdisjoint(range(5))
    assert protocol["sample_sizes"] == [100, 1000]
    assert protocol["validation_sizes"] == [20, 100, 500]
    assert tuple(protocol["coefficient_grid"]) == COEFFICIENTS
    study._validate_protocol(protocol)
