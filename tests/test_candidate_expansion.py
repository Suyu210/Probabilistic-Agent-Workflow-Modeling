"""Checks for sufficient-count fitting and training-only path expansion."""

from dataclasses import replace
import math

import pytest

import pawm.candidate_expansion as expansion
from pawm.candidate_expansion import (
    fit_training_candidates, penalty_shortlist, score_validation, training_nll_from_counts,
)
from pawm.regularization_experiment import (
    COEFFICIENTS, DOMAINS, FEATURE_NAMES, LABELS, generate_examples,
)
from pawm.state_regularization import (
    CandidateFit, ProjectedStateModel, choose_penalized, choose_regularization,
    choose_validation, evaluate_model,
)


def fitted_bank(n=100, seed=73):
    train = generate_examples("interaction", n, seed, "train")
    return train, fit_training_candidates(train, FEATURE_NAMES, DOMAINS, LABELS)


def test_count_loss_matches_hand_calculation_and_example_scoring_after_refit():
    examples = generate_examples("single_signal", 3, 19, "train")
    train = [replace(examples[0], action=LABELS[0])] * 2 + [replace(examples[1], action=LABELS[1])]
    model = ProjectedStateModel((), DOMAINS, LABELS)
    model.fit(train)
    expected = -(2 * math.log(3 / 5) + math.log(2 / 5)) / 3
    assert training_nll_from_counts(model) == pytest.approx(expected)
    assert training_nll_from_counts(model) == pytest.approx(evaluate_model(model, train)["nll"])
    model.fit([train[-1]])
    assert training_nll_from_counts(model) == pytest.approx(-math.log(2 / 3))


def test_count_loss_uses_observed_counts_without_predictions_or_unseen_states(monkeypatch):
    example = generate_examples("interaction", 1, 73, "train")[0]
    model = ProjectedStateModel(tuple(FEATURE_NAMES), DOMAINS, LABELS)
    model.fit([example] * 4)
    assert model.complexity == 32 and len(model.counts_by_state) == 1
    monkeypatch.setattr(model, "predict_proba", lambda _: pytest.fail("per-example scoring used"))
    assert training_nll_from_counts(model) == pytest.approx(-math.log(5 / 6))


def test_count_loss_requires_nonempty_fit():
    model = ProjectedStateModel((), DOMAINS, LABELS)
    with pytest.raises(ValueError, match="nonempty"):
        training_nll_from_counts(model)
    model.fit([])
    with pytest.raises(ValueError, match="nonempty"):
        training_nll_from_counts(model)


def test_all_subset_count_losses_match_existing_per_example_loss():
    train, candidates = fitted_bank()
    assert len(candidates) == 32
    assert [item.features for item in candidates] == sorted(
        (item.features for item in candidates), key=lambda features: (len(features), features))
    for item in candidates:
        assert item.train_nll == pytest.approx(evaluate_model(item.model, train)["nll"], abs=1e-13)
        assert item.validation_nll == math.inf


@pytest.mark.parametrize("scenario", ["single_signal", "interaction"])
def test_top_one_matches_original_path_and_final_selection_on_same_fitted_bank(scenario):
    train = generate_examples(scenario, 100, 83, "train")
    validation = generate_examples(scenario, 37, 83, "validation")
    candidates = score_validation(fit_training_candidates(train, FEATURE_NAMES, DOMAINS, LABELS), validation)
    shortlist = penalty_shortlist(candidates, COEFFICIENTS, len(train), top_k=1)
    expected = {choose_penalized(candidates, value, len(train)).features for value in COEFFICIENTS}
    assert {item.features for item in shortlist} == expected
    assert choose_validation(shortlist).features == choose_regularization(
        candidates, COEFFICIENTS, len(train))[0].features


def test_top_two_is_nested_and_has_at_most_ten_candidates_for_five_binary_features():
    train, candidates = fitted_bank()
    one = penalty_shortlist(candidates, COEFFICIENTS, len(train), 1)
    two = penalty_shortlist(candidates, COEFFICIENTS, len(train), 2)
    assert {item.features for item in one} <= {item.features for item in two}
    assert {item.features for item in two} <= {item.features for item in candidates}
    assert {item.complexity for item in one} == {item.complexity for item in two}
    assert len(two) <= 10
    assert two == sorted(two, key=lambda item: (item.complexity, item.features))


def small_bank():
    model = ProjectedStateModel((), DOMAINS, LABELS)
    return [
        CandidateFit((), 1, model, 0.7, 0.7),
        CandidateFit(("a",), 2, model, 0.3, 0.3),
        CandidateFit(("b",), 2, model, 0.4, 0.2),
        CandidateFit(("c",), 2, model, 0.5, 0.1),
        CandidateFit(("a", "b"), 4, model, 0.6, 0.0),
    ]


def test_expansion_retains_runner_up_but_never_adds_unvisited_complexity():
    candidates = small_bank()
    two = penalty_shortlist(candidates, [0, 100], 100, 2)
    assert [item.features for item in two] == [(), ("a",), ("b",)]
    assert all(item.complexity != 4 for item in two)


def test_training_ties_use_feature_names_independent_of_input_order():
    candidates = [replace(item, train_nll=0.3) for item in small_bank()[1:4]]
    assert [item.features for item in penalty_shortlist(candidates[::-1], [0], 100, 2)] == [("a",), ("b",)]


def test_expansion_reduces_oracle_restriction_but_need_not_reduce_selected_risk():
    candidates = small_bank()
    one = penalty_shortlist(candidates, [0], 100, 1)
    two = penalty_shortlist(candidates, [0], 100, 2)
    # Population risks are external diagnostic data, never arguments to selection.
    risk = {("a",): 0.2, ("b",): 0.5}
    assert min(risk[item.features] for item in two) <= min(risk[item.features] for item in one)
    assert risk[choose_validation(two).features] > risk[choose_validation(one).features]


def test_fit_and_shortlist_do_not_evaluate_validation(monkeypatch):
    monkeypatch.setattr(expansion, "evaluate_model", lambda *_: pytest.fail("validation accessed"))
    train, candidates = fitted_bank()
    expected = penalty_shortlist(candidates, COEFFICIENTS, len(train), 2)
    altered = [replace(item, validation_nll=-index) for index, item in enumerate(candidates)]
    actual = penalty_shortlist(altered, COEFFICIENTS, len(train), 2)
    assert [item.features for item in actual] == [item.features for item in expected]


def test_direct_baseline_can_skip_training_scoring_and_cannot_enter_penalty_path(monkeypatch):
    monkeypatch.setattr(expansion, "training_nll_from_counts", lambda _: pytest.fail("unused loss computed"))
    train = generate_examples("interaction", 10, 73, "train")
    candidates = fit_training_candidates(train, FEATURE_NAMES, DOMAINS, LABELS, score_training=False)
    assert all(math.isnan(item.train_nll) for item in candidates)
    with pytest.raises(ValueError, match="finite training"):
        penalty_shortlist(candidates, COEFFICIENTS, len(train), 2)
    scored = score_validation(candidates, train)
    assert math.isfinite(choose_validation(scored).validation_nll)


def test_validation_scores_only_shortlist_and_does_not_mutate_bank(monkeypatch):
    train, candidates = fitted_bank()
    shortlist = penalty_shortlist(candidates, COEFFICIENTS, len(train), 2)
    visited = []
    original = expansion.evaluate_model

    def spy(model, examples):
        visited.append(model.features)
        return original(model, examples)

    monkeypatch.setattr(expansion, "evaluate_model", spy)
    scored = score_validation(shortlist, train[:7])
    assert visited == [item.features for item in shortlist]
    assert all(item.validation_nll == math.inf for item in candidates)
    assert all(math.isfinite(item.validation_nll) for item in scored)
    assert all(before is not after and before.model is after.model for before, after in zip(shortlist, scored))


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, None])
def test_invalid_top_k_is_rejected(top_k):
    with pytest.raises(ValueError, match="positive integer"):
        penalty_shortlist(small_bank(), [0], 100, top_k)


def test_invalid_or_empty_inputs_are_rejected():
    with pytest.raises(ValueError, match="nonempty"):
        fit_training_candidates([], FEATURE_NAMES, DOMAINS, LABELS)
    for candidates, coefficients in (([], [0]), (small_bank(), [])):
        with pytest.raises(ValueError, match="nonempty"):
            penalty_shortlist(candidates, coefficients, 100)
    for coefficient, n_train in ((-1, 100), (math.inf, 100), (0, 0)):
        with pytest.raises(ValueError):
            penalty_shortlist(small_bank(), [coefficient], n_train)
    with pytest.raises(ValueError, match="nonempty"):
        score_validation(small_bank(), [])
