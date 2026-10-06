"""Independent latent/channel checks for the corruption evaluation formula."""

from dataclasses import replace
from itertools import product
import math

import pytest

from pawm.expansion_experiment import binary_entropy, exact_risks
from pawm.regularization_experiment import DOMAINS, FEATURE_NAMES, LABELS, generate_examples
from pawm.robustness_evaluation import (
    corrupt_training_labels, effective_flip_probability, exact_corrupted_risk,
)
from pawm.schema import Example, State
from pawm.state_regularization import ProjectedStateModel


def brute_force_latent_channel_risk(model, scenario, rho, base):
    """Sum latent contexts x, channel masks e, and latent outcome noise b."""
    terms = []
    for latent in product((0, 1), repeat=5):
        signal = latent[0] if scenario == "single_signal" else latent[0] ^ latent[1]
        for mask in product((0, 1), repeat=2):
            mass = math.prod(rho if flip else 1 - rho for flip in mask) / 32
            observed = (latent[0] ^ mask[0], latent[1] ^ mask[1], *latent[2:])
            fields = {field: DOMAINS[field][bit] for field, bit in zip(FEATURE_NAMES, observed)}
            example = Example("enumeration", 0, State(task_type="controlled", **fields),
                              LABELS[0], True, 0, 0)
            probabilities = model.predict_proba(example)
            for outcome_flip in (0, 1):
                weight = base if outcome_flip else 1 - base
                if mass and weight:
                    terms.append(-mass * weight * math.log(probabilities[LABELS[signal ^ outcome_flip]]))
    return math.fsum(terms)


@pytest.mark.parametrize("scenario", ["single_signal", "interaction"])
@pytest.mark.parametrize("rho", [0.0, 0.1, 0.2, 0.49])
@pytest.mark.parametrize("base", [0.0, 0.1])
def test_analytic_risk_matches_independent_latent_and_channel_enumeration(scenario, rho, base):
    train = generate_examples(scenario, 47, 41, "train", flip_probability=base)
    for features in ((), FEATURE_NAMES[:1], FEATURE_NAMES[:2], FEATURE_NAMES):
        model = ProjectedStateModel(features, DOMAINS, LABELS)
        model.fit(train)
        actual = exact_corrupted_risk(model, scenario, rho, base)
        expected = brute_force_latent_channel_risk(model, scenario, rho, base)
        assert actual["risk"] == pytest.approx(expected, abs=2e-14)
        assert actual["excess_risk"] >= -2e-14
        assert actual["risk"] == pytest.approx(actual["bayes_risk"] + actual["excess_risk"])


def test_formula_values_and_zero_corruption_endpoint():
    assert effective_flip_probability("single_signal", 0.2) == pytest.approx(0.26)
    assert effective_flip_probability("interaction", 0.2) == pytest.approx(0.356)
    for scenario in ("single_signal", "interaction"):
        assert effective_flip_probability(scenario, 0.0) == 0.1
        train = generate_examples(scenario, 31, 9, "train")
        model = ProjectedStateModel(FEATURE_NAMES, DOMAINS, LABELS)
        model.fit(train)
        result = exact_corrupted_risk(model, scenario, 0)
        assert result["risk"] == exact_risks(model, scenario, 0.1, 0.5)["risk_iid"]
        assert result["bayes_risk"] == binary_entropy(0.1)


@pytest.mark.parametrize("scenario", ["single_signal", "interaction"])
def test_noisy_observation_bayes_predictor_has_zero_excess_risk(scenario):
    rho, base = 0.2, 0.1
    # Independently obtain P(Y differs from the observed rule) by enumerating
    # the two channel flips and the original outcome noise.
    mismatch_terms = []
    for e1, e2, outcome_noise in product((0, 1), repeat=3):
        mismatch = (e1 ^ outcome_noise) if scenario == "single_signal" else (e1 ^ e2 ^ outcome_noise)
        if mismatch:
            mismatch_terms.append((rho if e1 else 1 - rho) * (rho if e2 else 1 - rho)
                                  * (base if outcome_noise else 1 - base))
    probability = math.fsum(mismatch_terms)

    class BayesPredictor:
        def predict_proba(self, example):
            x1 = DOMAINS[FEATURE_NAMES[0]].index(getattr(example.state, FEATURE_NAMES[0]))
            x2 = DOMAINS[FEATURE_NAMES[1]].index(getattr(example.state, FEATURE_NAMES[1]))
            signal = x1 if scenario == "single_signal" else x1 ^ x2
            p1 = 1 - probability if signal else probability
            return {LABELS[0]: 1 - p1, LABELS[1]: p1}

    result = exact_corrupted_risk(BayesPredictor(), scenario, rho, base)
    assert result["excess_risk"] == pytest.approx(0, abs=2e-14)
    assert result["bayes_risk"] > binary_entropy(base)


def test_corruption_is_nested_reproducible_prefix_paired_and_nonmutating():
    clean = generate_examples("interaction", 1000, 301, "train")
    saved = list(clean)
    low = corrupt_training_labels(clean, "interaction", 301, 0.1)
    high = corrupt_training_labels(clean, "interaction", 301, 0.2)
    changed_low = {i for i, (a, b) in enumerate(zip(clean, low)) if a.action != b.action}
    changed_high = {i for i, (a, b) in enumerate(zip(clean, high)) if a.action != b.action}
    assert changed_low < changed_high
    assert low == corrupt_training_labels(clean, "interaction", 301, 0.1)
    assert high[:100] == corrupt_training_labels(clean[:100], "interaction", 301, 0.2)
    assert clean == saved
    assert all(a is not b and a.state is b.state and replace(b, action=a.action) == a
               for a, b in zip(clean, high))


def test_corruption_endpoints_and_random_stream_are_independent_of_action_values():
    clean = generate_examples("single_signal", 100, 307, "train")
    assert corrupt_training_labels(clean, "single_signal", 307, 0) == clean
    full = corrupt_training_labels(clean, "single_signal", 307, 1)
    assert all(a.action != b.action for a, b in zip(clean, full))
    original = corrupt_training_labels(clean, "single_signal", 307, 0.2)
    flipped_input = corrupt_training_labels(full, "single_signal", 307, 0.2)
    assert all((a.action != b.action) == (c.action != d.action)
               for a, b, c, d in zip(clean, original, full, flipped_input))
    assert corrupt_training_labels([], "single_signal", 307, 0.2) == []


@pytest.mark.parametrize("probability", [-0.1, 1.1, math.nan, math.inf])
def test_invalid_training_corruption_probability_is_rejected(probability):
    with pytest.raises(ValueError, match="probability"):
        corrupt_training_labels([], "single_signal", 1, probability)


@pytest.mark.parametrize("probability", [-0.1, 0.5, 1.0, math.nan, math.inf])
def test_invalid_signal_corruption_or_base_probability_is_rejected(probability):
    with pytest.raises(ValueError, match="input_flip_probability"):
        effective_flip_probability("interaction", probability)
    with pytest.raises(ValueError, match="base_flip_probability"):
        effective_flip_probability("interaction", 0.1, probability)


def test_unknown_scenario_seed_and_label_are_rejected():
    with pytest.raises(ValueError, match="scenario"):
        effective_flip_probability("unknown", 0.1)
    with pytest.raises(ValueError, match="scenario"):
        corrupt_training_labels([], "unknown", 1, 0.1)
    with pytest.raises(ValueError, match="seed"):
        corrupt_training_labels([], "single_signal", -1, 0.1)
    example = generate_examples("single_signal", 1, 1, "train")[0]
    with pytest.raises(ValueError, match="binary catalog"):
        corrupt_training_labels([replace(example, action="unknown")], "single_signal", 1, 0.1)
