"""Independent channel-law checks and finite-sample selection-boundary tests."""

import csv
import json
import math
from itertools import product

import pytest

from pawm import tradeoff_mechanism as study
from pawm.confidence_regularization import ShrunkModel, confidence_objective
from pawm.regularization_experiment import DOMAINS, FEATURE_NAMES, LABELS, generate_examples
from pawm.robustness_evaluation import exact_corrupted_risk
from pawm.state_regularization import ProjectedStateModel


def protocol():
    value = json.loads(study.DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    value.update(sample_sizes=[12], validation_size=7, seeds=[600, 601])
    return value


def read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize("scenario", ["single_signal", "interaction"])
@pytest.mark.parametrize("rho", [0.1, 0.2, 0.3])
def test_channel_probability_matches_independent_flip_mask_enumeration(scenario, rho):
    terms = []
    for e1, e2 in product((0, 1), repeat=2):
        rule_flipped = e1 if scenario == "single_signal" else e1 ^ e2
        if rule_flipped:
            terms.append((rho if e1 else 1 - rho) * (rho if e2 else 1 - rho))
    delta = math.fsum(terms)
    assert study.channel_flip_probability(scenario, rho) == pytest.approx(delta)
    for u in (0, 0.025, 0.05, 0.075, 0.1):
        assert study.exposure_beta(scenario, rho, u) * delta == pytest.approx(u)


@pytest.mark.parametrize("scenario", ["single_signal", "interaction"])
def test_ideal_cache_objective_matches_clean_and_reference_latent_channel(scenario):
    for e in (0.05, 0.1, 0.2, 0.3):
        for rho in (0.1, 0.2, 0.3):
            u = 0.075
            beta = study.exposure_beta(scenario, rho, u)
            cache = study.ideal_channel_cache(scenario, rho, u, e)
            for shrinkage in (0.0, 0.19, 0.47):
                clean_terms, ref_terms = [], []
                for latent1, latent2, label_noise in product((0, 1), repeat=3):
                    latent_rule = latent1 if scenario == "single_signal" else latent1 ^ latent2
                    label = latent_rule ^ label_noise
                    mass = (e if label_noise else 1 - e) / 4
                    for e1, e2 in product((0, 1), repeat=2):
                        observed_rule = (latent1 ^ e1) if scenario == "single_signal" else latent1 ^ e1 ^ latent2 ^ e2
                        q = 1 - e if observed_rule == label else e
                        loss = -math.log((1 - shrinkage) * q + shrinkage / 2)
                        ref_terms.append(mass * (rho if e1 else 1 - rho) * (rho if e2 else 1 - rho) * loss)
                        if (e1, e2) == (0, 0):
                            clean_terms.append(mass * loss)
                expected = (1 - beta) * math.fsum(clean_terms) + beta * math.fsum(ref_terms)
                assert confidence_objective(cache, 2, shrinkage) == pytest.approx(expected, abs=1e-13)


def test_all_ideal_errors_and_mechanisms_obey_lambda_twice_exposure():
    rows = study.ideal_checks(protocol())
    assert len(rows) == 120
    assert all(abs(row["shrinkage"] - 2 * row["u"]) <= 5e-7 for row in rows)
    assert {row["base_error"] for row in rows} == {0.05, 0.1, 0.2, 0.3}
    for row in rows:
        predicted_error = row["base_error"] + row["shrinkage"] * (0.5 - row["base_error"])
        truth = row["mixed_error"]
        cross_entropy = -(1 - truth) * math.log(1 - predicted_error) - truth * math.log(predicted_error)
        assert row["objective"] == pytest.approx(cross_entropy, abs=1e-14)
        assert -1e-14 <= row["objective"] - row["bayes_risk"] <= 2e-12


@pytest.mark.parametrize("scenario", ["single_signal", "interaction"])
def test_same_exposure_has_same_population_risk_for_an_arbitrary_fixed_predictor(scenario):
    base = ProjectedStateModel(FEATURE_NAMES, DOMAINS, LABELS)
    base.fit(generate_examples(scenario, 37, 887, "arbitrary_base"))
    model = ShrunkModel(base, 0.2)
    clean = exact_corrupted_risk(model, scenario, 0)["risk"]
    for u in (0.0, 0.025, 0.05, 0.075, 0.1):
        risks = []
        for rho in (0.1, 0.2, 0.3):
            beta = study.exposure_beta(scenario, rho, u)
            reference = exact_corrupted_risk(model, scenario, rho)["risk"]
            risks.append((1 - beta) * clean + beta * reference)
        assert max(risks) - min(risks) < 1e-14


@pytest.mark.parametrize("n_labels", [3, 5])
def test_multiclass_symmetric_channel_equals_uniform_contrast_shrinkage(n_labels):
    raw = [index ** 2 + 0.3 for index in range(1, n_labels + 1)]
    probabilities = [value / math.fsum(raw) for value in raw]
    for u in (0.0, 0.025, 0.1, 0.4):
        transition = [[1 - u if i == j else u / (n_labels - 1)
                       for j in range(n_labels)] for i in range(n_labels)]
        transformed = [math.fsum(weight * q for weight, q in zip(row, probabilities))
                       for row in transition]
        shrinkage = n_labels * u / (n_labels - 1)
        expected = [(1 - shrinkage) * q + shrinkage / n_labels for q in probabilities]
        assert transformed == pytest.approx(expected, abs=1e-14)


def test_small_study_is_reproducible_complete_and_preserves_shared_base(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    metadata = study.run_study(first, protocol())
    study.run_study(second, protocol())
    assert metadata["fitted_condition_count"] == 4
    expected = dict(metrics=60, summary=30, invariance=20, invariance_summary=10,
                    paired_differences=60, paired_summary=30, ideal_checks=120)
    for name, count in expected.items():
        assert len(read(first / f"{name}.csv")) == count
    for path in first.iterdir():
        assert path.read_bytes() == (second / path.name).read_bytes()
    rows = read(first / "metrics.csv")
    for scenario in ("single_signal", "interaction"):
        for seed in ("600", "601"):
            family = [row for row in rows if row["scenario"] == scenario and row["seed"] == seed]
            assert len(family) == 15
            assert len({(row["features"], row["complexity"]) for row in family}) == 1
            for row in family:
                assert float(row["beta"]) * float(row["delta"]) == pytest.approx(float(row["u"]))
    with pytest.raises(FileExistsError):
        study.run_study(first, protocol())


def test_population_risks_cannot_change_any_mechanism_solution(tmp_path, monkeypatch):
    p = protocol()
    p.update(scenarios=["interaction"], seeds=[600])
    study.run_study(tmp_path / "real", p)
    monkeypatch.setattr(study, "exact_corrupted_risk", lambda model, scenario, rho, *args: {"risk": 9 + rho})
    study.run_study(tmp_path / "changed", p)
    fields = ("scenario", "n_train", "seed", "features", "rho_ref", "u", "beta", "shrinkage",
              "validation_clean", "validation_reference")
    choices = lambda directory: [tuple(row[field] for field in fields)
                                 for row in read(directory / "metrics.csv")]
    assert choices(tmp_path / "real") == choices(tmp_path / "changed")


def test_all_channel_paths_are_frozen_before_first_population_call(tmp_path, monkeypatch):
    original = study.freeze_mechanism
    frozen_calls = []

    def freeze_spy(*args):
        frozen = original(*args)
        frozen_calls.append(frozen)
        return frozen

    evaluations = []

    def risk_spy(model, scenario, rho, *args):
        assert frozen_calls and len(frozen_calls[-1]) == 15
        assert model in [item["model"] for item in frozen_calls[-1]]
        evaluations.append(rho)
        return {"risk": 0.4 + rho}

    monkeypatch.setattr(study, "freeze_mechanism", freeze_spy)
    monkeypatch.setattr(study, "exact_corrupted_risk", risk_spy)
    p = protocol()
    p.update(scenarios=["single_signal"], seeds=[600])
    study.run_study(tmp_path, p)
    assert len(frozen_calls) == 1 and len(evaluations) == 30


def test_spread_and_pairing_use_same_fit_exposure_and_correct_direction():
    rows = [dict(scenario="single_signal", n_train=100, seed=seed, u=u, rho_ref=rho,
        features="x", complexity=2, essential_retained=1, shrinkage=2*u+rho+seed/1000,
        lambda_error=rho+seed/1000, absolute_lambda_error=rho+seed/1000,
        risk_clean=3*rho+seed, risk_reference=rho, mixture_risk=2*rho+seed,
        mixture_excess_risk=2*rho+seed-0.3, validation_clean=rho, validation_reference=rho)
        for seed in (1, 2) for u in (0.0, 0.1) for rho in (0.1, 0.2, 0.3)]
    _, spreads, _, pairs, _ = study.summarize(rows)
    assert len(spreads) == 4 and len(pairs) == 12
    for row in spreads:
        assert row["lambda_range"] == pytest.approx(0.2)
        assert row["clean_risk_range"] == pytest.approx(0.6)
        assert row["mixture_risk_range"] == pytest.approx(0.4)
    for row in pairs:
        assert row["shrinkage_difference"] == pytest.approx(row["rho_ref_b"] - row["rho_ref_a"])
        assert row["clean_risk_difference"] == pytest.approx(3 * (row["rho_ref_b"] - row["rho_ref_a"]))
        assert row["mixture_risk_difference"] == pytest.approx(2 * (row["rho_ref_b"] - row["rho_ref_a"]))


def test_frozen_settings_and_invalid_exposure_are_rejected():
    p = json.loads(study.DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    assert p["seeds"] == list(range(600, 630))
    study._validate_protocol(p)
    p["exposures"] = [0, 0.1]
    with pytest.raises(ValueError, match="frozen"):
        study._validate_protocol(p)
    for exposure in (-0.1, 0.11, math.nan, math.inf):
        with pytest.raises(ValueError, match="exposure"):
            study.exposure_beta("single_signal", 0.1, exposure)
    for rho in (0, 0.5, math.nan):
        with pytest.raises(ValueError, match="reference_input_flip"):
            study.channel_flip_probability("single_signal", rho)
