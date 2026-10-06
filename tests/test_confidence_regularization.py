"""Independent checks of empirical augmentation and convex scalar optimization."""

from dataclasses import replace
from itertools import product
import math

import pytest

from pawm.confidence_regularization import (
    ShrunkModel, build_confidence_cache, confidence_derivative, confidence_objective,
    solve_shrinkage,
)
from pawm.regularization_experiment import DOMAINS, FEATURE_NAMES, LABELS, generate_examples
from pawm.schema import Example, State
from pawm.state_regularization import ProjectedStateModel


def fitted_model():
    train = generate_examples("interaction", 41, 101, "train")
    model = ProjectedStateModel(FEATURE_NAMES, DOMAINS, LABELS)
    model.fit(train)
    return model


@pytest.mark.parametrize("mix_weight", [0.0, 0.5, 1.0])
def test_cache_matches_independent_clean_plus_four_mask_expectation(mix_weight):
    model = fitted_model()
    validation = generate_examples("interaction", 13, 102, "validation")
    saved = list(validation)
    cache = build_confidence_cache(model, validation, mix_weight, 0.2)
    assert len(cache) == len(validation) * (1 if mix_weight == 0 else 4)
    assert math.fsum(weight for _, weight in cache) == pytest.approx(1)
    for shrinkage in (0.0, 0.37, 1.0):
        wrapper = ShrunkModel(model, shrinkage)
        clean = -math.fsum(math.log(wrapper.predict_proba(e)[e.action]) for e in validation) / len(validation)
        augmented_terms = []
        for example in validation:
            for e1, e2 in product((0, 1), repeat=2):
                fields = {}
                for field, flipped in zip(FEATURE_NAMES[:2], (e1, e2)):
                    bit = DOMAINS[field].index(getattr(example.state, field))
                    fields[field] = DOMAINS[field][bit ^ flipped]
                observed = replace(example, state=replace(example.state, **fields))
                weight = (0.2 if e1 else 0.8) * (0.2 if e2 else 0.8) / len(validation)
                augmented_terms.append(-weight * math.log(wrapper.predict_proba(observed)[example.action]))
        expected = (1 - mix_weight) * clean + mix_weight * math.fsum(augmented_terms)
        assert confidence_objective(cache, 2, shrinkage) == pytest.approx(expected, abs=1e-14)
    assert validation == saved


def test_clean_cache_skips_masks_and_robust_cache_preserves_every_recorded_label():
    model = fitted_model()
    validation = generate_examples("single_signal", 3, 11, "validation")
    seen = []
    original = model.predict_proba

    def spy(example):
        seen.append(example)
        return original(example)

    model.predict_proba = spy
    build_confidence_cache(model, validation, 0.0, 0.2)
    assert seen == validation
    seen.clear()
    build_confidence_cache(model, validation, 0.5, 0.2)
    assert len(seen) == 12
    for index, example in enumerate(validation):
        assert all(augmented.action == example.action and augmented.trace_id == example.trace_id
                   for augmented in seen[index * 4:(index + 1) * 4])


@pytest.mark.parametrize("shrinkage", [0.0, 0.4, 0.999, 1.0])
def test_wrapper_preserves_simplex_and_rank_until_uniform_endpoint(shrinkage):
    model = fitted_model()
    wrapper = ShrunkModel(model, shrinkage)
    assert wrapper.base is model and wrapper.labels == model.labels
    for example in generate_examples("interaction", 30, 13, "validation"):
        base, result = model.predict_proba(example), wrapper.predict_proba(example)
        assert math.fsum(result.values()) == pytest.approx(1)
        assert all(0 < value < 1 for value in result.values())
        if shrinkage < 1:
            assert max(base, key=base.get) == max(result, key=result.get)
            assert result[LABELS[0]] - result[LABELS[1]] == pytest.approx(
                (1 - shrinkage) * (base[LABELS[0]] - base[LABELS[1]]))
        else:
            assert result == {label: 0.5 for label in LABELS}


@pytest.mark.parametrize("cache,expected", [
    ([(0.9, 1.0)], 0.0), ([(0.1, 1.0)], 1.0),
    ([(0.5, 0.2), (0.5, 0.8)], 0.0),
    ([(0.9, 0.5), (0.1, 0.5)], 1.0),
])
def test_endpoint_and_flat_objectives_are_solved_without_bisection(cache, expected):
    solution = solve_shrinkage(cache, 2, max_bisections=0)
    assert solution.shrinkage == expected
    assert solution.iterations == solution.bracket_width == 0
    assert solution.objective == confidence_objective(cache, 2, expected)


def test_derivative_matches_finite_differences_and_is_monotone():
    cache = [(0.9, 0.8), (0.1, 0.2)]
    derivatives = [confidence_derivative(cache, 2, index / 20) for index in range(21)]
    assert derivatives == sorted(derivatives)
    for shrinkage in (0.1, 0.37, 0.9):
        step = 1e-6
        numeric = (confidence_objective(cache, 2, shrinkage + step)
                   - confidence_objective(cache, 2, shrinkage - step)) / (2 * step)
        assert confidence_derivative(cache, 2, shrinkage) == pytest.approx(numeric, abs=1e-9)


def test_bisection_matches_dense_grid_and_reports_actual_bracket():
    cache = [(0.9, 0.813), (0.1, 0.187)]
    solution = solve_shrinkage(cache, 2)
    # The fitted top-label probability must equal its empirical frequency.
    expected = (0.9 - 0.813) / 0.4
    assert abs(solution.shrinkage - expected) <= solution.bracket_width / 2
    assert solution.bracket_width <= 1e-6
    assert solution.iterations == 20
    grid_best = min(confidence_objective(cache, 2, index / 10000) for index in range(10001))
    assert solution.objective <= grid_best + 1e-12


@pytest.mark.parametrize("scenario,expected", [("single_signal", 0.2), ("interaction", 0.32)])
def test_ideal_predictor_has_analytic_mixture_shrinkage(scenario, expected):
    class IdealPredictor:
        labels = LABELS

        def predict_proba(self, example):
            x1, x2 = (DOMAINS[field].index(getattr(example.state, field)) for field in FEATURE_NAMES[:2])
            signal = x1 if scenario == "single_signal" else x1 ^ x2
            return {LABELS[signal]: 0.9, LABELS[1 - signal]: 0.1}

    # Exact empirical table: each context has nine majority and one minority
    # recorded labels. The cache sees records only, with no conditional oracle.
    examples = []
    for bits in product((0, 1), repeat=5):
        fields = {field: DOMAINS[field][bit] for field, bit in zip(FEATURE_NAMES, bits)}
        signal = bits[0] if scenario == "single_signal" else bits[0] ^ bits[1]
        for index in range(10):
            action = LABELS[signal if index < 9 else 1 - signal]
            examples.append(Example(str(bits), index, State(task_type="controlled", **fields), action, True, 0, 0))
    cache = build_confidence_cache(IdealPredictor(), examples, 0.5, 0.2)
    solution = solve_shrinkage(cache, 2)
    assert solution.shrinkage == pytest.approx(expected, abs=5e-7)
    assert solution.objective < confidence_objective(cache, 2, 0)


def test_insufficient_iteration_budget_is_not_reported_as_convergence():
    cache = [(0.9, 0.813), (0.1, 0.187)]
    with pytest.raises(RuntimeError, match="insufficient"):
        solve_shrinkage(cache, 2, max_bisections=19)


@pytest.mark.parametrize("value", [-0.1, 1.1, math.nan, math.inf])
def test_invalid_shrinkage_or_mixture_weight_is_rejected(value):
    model = fitted_model()
    validation = generate_examples("interaction", 1, 13, "validation")
    with pytest.raises(ValueError, match="shrinkage"):
        ShrunkModel(model, value)
    with pytest.raises(ValueError, match="mix_weight"):
        build_confidence_cache(model, validation, value, 0.2)


def test_invalid_cache_and_solver_settings_are_rejected():
    for cache in ([], [(0.0, 1.0)], [(math.nan, 1.0)], [(0.5, -1.0)], [(0.5, 0.0)], [(0.5, math.inf)]):
        with pytest.raises(ValueError, match="cache"):
            solve_shrinkage(cache, 2)
    with pytest.raises(ValueError, match="n_labels"):
        solve_shrinkage([(0.9, 1)], 0)
    with pytest.raises(ValueError, match="tolerance"):
        solve_shrinkage([(0.9, 1)], 2, tolerance=0)
    with pytest.raises(ValueError, match="max_bisections"):
        solve_shrinkage([(0.9, 1)], 2, max_bisections=-1)
    model = fitted_model()
    with pytest.raises(ValueError, match="nonempty"):
        build_confidence_cache(model, [], 0.5, 0.2)
    validation = generate_examples("interaction", 1, 13, "validation")
    with pytest.raises(ValueError, match="reference_input_flip"):
        build_confidence_cache(model, validation, 0.5, 0.5)
