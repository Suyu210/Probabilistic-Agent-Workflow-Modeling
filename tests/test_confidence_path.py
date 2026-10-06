"""Shared-prediction path and empirical clean-budget selection checks."""

from dataclasses import replace
from itertools import product
import math

import pytest

from pawm.confidence_path import (
    BETA_GRID, ConfidencePathCache, ConfidencePathPoint, build_path_cache,
    select_budget, solve_confidence_path,
)
from pawm.confidence_regularization import (
    ShrunkModel, build_confidence_cache, confidence_objective, solve_shrinkage,
)
from pawm.regularization_experiment import DOMAINS, FEATURE_NAMES, LABELS, generate_examples
from pawm.schema import Example, State
from pawm.state_regularization import ProjectedStateModel


def fitted_model(scenario="interaction", seed=111):
    model = ProjectedStateModel(FEATURE_NAMES, DOMAINS, LABELS)
    model.fit(generate_examples(scenario, 53, seed, "train"))
    return model


@pytest.mark.parametrize("scenario", ["single_signal", "interaction"])
def test_path_matches_independent_cache_and_solver_for_every_beta(scenario):
    model = fitted_model(scenario)
    validation = generate_examples(scenario, 31, 112, "validation")
    path_cache = build_path_cache(model, validation)
    assert len(path_cache.probabilities) == 4 * len(validation)
    assert math.fsum(path_cache.clean_weights) == pytest.approx(1)
    assert math.fsum(path_cache.perturbed_weights) == pytest.approx(1)
    path = solve_confidence_path(path_cache)
    clean = build_confidence_cache(model, validation, 0, 0.2)
    perturbed = build_confidence_cache(model, validation, 1, 0.2)
    for point in path:
        independent_cache = build_confidence_cache(model, validation, point.beta, 0.2)
        independent = solve_shrinkage(independent_cache, 2)
        assert point.shrinkage == pytest.approx(independent.shrinkage, abs=1e-6)
        assert point.objective == pytest.approx(independent.objective, abs=1e-12)
        assert point.clean_objective == pytest.approx(confidence_objective(clean, 2, point.shrinkage))
        assert point.reference_objective == pytest.approx(confidence_objective(perturbed, 2, point.shrinkage))
        assert point.objective == pytest.approx(
            (1 - point.beta) * point.clean_objective + point.beta * point.reference_objective)
        wrapper = ShrunkModel(model, point.shrinkage)
        clean_mean = -math.fsum(math.log(wrapper.predict_proba(e)[e.action]) for e in validation) / len(validation)
        assert point.clean_objective == pytest.approx(clean_mean)


@pytest.mark.parametrize("scenario,seed", [("single_signal", 111), ("single_signal", 112),
                                           ("interaction", 111), ("interaction", 112)])
def test_empirical_path_is_pareto_monotone_with_numerical_tolerance(scenario, seed):
    model = fitted_model(scenario, seed)
    validation = generate_examples(scenario, 37, seed + 10, "validation")
    path = solve_confidence_path(build_path_cache(model, validation))
    for left, right in zip(path, path[1:]):
        assert left.clean_objective <= right.clean_objective + 2e-6
        assert left.reference_objective + 2e-6 >= right.reference_objective


@pytest.mark.parametrize("scenario,slope", [("single_signal", 0.4), ("interaction", 0.64)])
def test_ideal_population_table_has_linear_shrinkage_path(scenario, slope):
    class IdealPredictor:
        labels = LABELS

        def predict_proba(self, example):
            x1, x2 = (DOMAINS[field].index(getattr(example.state, field)) for field in FEATURE_NAMES[:2])
            signal = x1 if scenario == "single_signal" else x1 ^ x2
            return {LABELS[signal]: 0.9, LABELS[1 - signal]: 0.1}

    validation = []
    for bits in product((0, 1), repeat=5):
        fields = {field: DOMAINS[field][bit] for field, bit in zip(FEATURE_NAMES, bits)}
        signal = bits[0] if scenario == "single_signal" else bits[0] ^ bits[1]
        for index in range(10):
            action = LABELS[signal if index < 9 else 1 - signal]
            validation.append(Example(str(bits), index, State(task_type="controlled", **fields), action, True, 0, 0))
    path = solve_confidence_path(build_path_cache(IdealPredictor(), validation))
    for point in path:
        assert point.shrinkage == pytest.approx(slope * point.beta, abs=5e-7)


def test_extra_betas_need_no_predictions_and_cache_does_not_modify_examples(monkeypatch):
    model = fitted_model()
    validation = generate_examples("interaction", 9, 113, "validation")
    saved = list(validation)
    calls = []
    predict = model.predict_proba

    def spy(example):
        calls.append(example)
        return predict(example)

    monkeypatch.setattr(model, "predict_proba", spy)
    cache = build_path_cache(model, validation)
    assert len(calls) == 4 * len(validation)
    assert all(calls[index * 4 + mask].action == validation[index].action
               for index in range(len(validation)) for mask in range(4))
    monkeypatch.setattr(model, "predict_proba", lambda _: pytest.fail("prediction while reweighting"))
    solve_confidence_path(cache, [0, 1])
    solve_confidence_path(cache, BETA_GRID)
    solve_confidence_path(cache, [0, 0.05, 0.15, 0.35, 0.6, 0.9, 1])
    assert validation == saved


def point(beta, clean, reference=0.2):
    return ConfidencePathPoint(beta, beta, 0, (1 - beta) * clean + beta * reference,
                               0, clean, reference)


def test_budget_chooses_largest_feasible_grid_beta_using_only_clean_validation():
    path = [point(0, 0.4), point(0.1, 0.405), point(0.25, 0.41), point(0.5, 0.415), point(1, 0.43)]
    selected = select_budget(path, 0.01)
    assert selected.beta == 0.25
    # Deliberately reverse every unused objective; the budget rule cannot see
    # population risks and does not select by the reference objective either.
    altered = [replace(p, objective=100 - p.beta, reference_objective=100 - p.beta) for p in path]
    assert select_budget(altered[::-1], 0.01).beta == selected.beta
    assert select_budget(path, 0).beta == 0
    assert select_budget(path, 1).beta == 1


def test_budget_baseline_is_clean_optimal_path_point_not_unshrunk_base():
    path = [replace(point(0, 0.3), shrinkage=0.2), point(0.25, 0.309), point(0.5, 0.32)]
    assert select_budget(path, 0.01).beta == 0.25


def test_flat_and_identical_channels_have_deterministic_path_and_budget_selection():
    flat = ConfidencePathCache((0.5, 0.5), (1.0, 0.0), (0.0, 1.0), 2)
    path = solve_confidence_path(flat)
    assert all(p.shrinkage == p.iterations == 0 for p in path)
    assert select_budget(path, 0).beta == 1
    model = fitted_model()
    validation = generate_examples("interaction", 11, 115, "validation")
    cache = build_path_cache(model, validation, reference_input_flip=0)
    assert len(cache.probabilities) == len(validation)
    assert cache.clean_weights == cache.perturbed_weights
    identical = solve_confidence_path(cache)
    assert all(p.shrinkage == identical[0].shrinkage for p in identical)


@pytest.mark.parametrize("grid", [[], [0, 0], [-0.1], [1.1], [math.nan], [math.inf]])
def test_invalid_beta_grids_are_rejected(grid):
    cache = ConfidencePathCache((0.5,), (1.0,), (1.0,), 2)
    with pytest.raises(ValueError, match="beta_grid"):
        solve_confidence_path(cache, grid)


def test_unsorted_beta_grid_is_returned_in_increasing_order():
    cache = ConfidencePathCache((0.5,), (1.0,), (1.0,), 2)
    assert [p.beta for p in solve_confidence_path(cache, [1, 0.5, 0])] == [0, 0.5, 1]


@pytest.mark.parametrize("budget", [-0.1, math.nan, math.inf])
def test_invalid_budgets_are_rejected(budget):
    with pytest.raises(ValueError, match="budget"):
        select_budget([point(0, 0.3)], budget)


def test_invalid_paths_caches_and_validation_are_rejected():
    with pytest.raises(ValueError, match="beta-zero"):
        select_budget([point(0.5, 0.3)])
    for path in ([], [point(0, 0.3), point(0, 0.3)], [point(0, math.nan)]):
        with pytest.raises(ValueError, match="path"):
            select_budget(path)
    for cache in (ConfidencePathCache((), (), (), 2),
                  ConfidencePathCache((0.5,), (1.0, 0.0), (1.0,), 2),
                  ConfidencePathCache((0.0,), (1.0,), (1.0,), 2),
                  ConfidencePathCache((0.5,), (0.5,), (1.0,), 2),
                  ConfidencePathCache((0.5,), (1.0,), (-1.0,), 2)):
        with pytest.raises(ValueError, match="cache"):
            solve_confidence_path(cache)
    model = fitted_model()
    with pytest.raises(ValueError, match="nonempty"):
        build_path_cache(model, [])
    validation = generate_examples("interaction", 1, 115, "validation")
    with pytest.raises(ValueError, match="reference_input_flip"):
        build_path_cache(model, validation, reference_input_flip=0.5)
