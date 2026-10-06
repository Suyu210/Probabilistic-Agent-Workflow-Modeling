"""An empirical clean/perturbed confidence path with shared predictions."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import product
from typing import Sequence

from .confidence_regularization import confidence_objective, solve_shrinkage
from .regularization_experiment import DOMAINS, FEATURE_NAMES
from .schema import Example


BETA_GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


@dataclass(frozen=True)
class ConfidencePathCache:
    probabilities: tuple[float, ...]
    clean_weights: tuple[float, ...]
    perturbed_weights: tuple[float, ...]
    n_labels: int


@dataclass(frozen=True)
class ConfidencePathPoint:
    beta: float
    shrinkage: float
    iterations: int
    objective: float
    bracket_width: float
    clean_objective: float
    reference_objective: float


def build_path_cache(
    model, validation: list[Example], reference_input_flip: float = 0.2,
) -> ConfidencePathCache:
    """Predict each retained validation/mask pair once for every later beta.

    The zero-flip mask carries both the clean and reference-channel weights.
    Zero-mass masks are omitted. At reference rate 0.2 this uses four predictions
    per record; recorded labels and the fitted model are unchanged.
    """
    if not validation:
        raise ValueError("validation must be nonempty")
    if not 0 <= reference_input_flip < 0.5:
        raise ValueError("reference_input_flip must lie in [0, 0.5)")
    if not model.labels or len(set(model.labels)) != len(model.labels):
        raise ValueError("model labels must be nonempty and unique")
    probabilities, clean_weights, perturbed_weights = [], [], []
    masks = []
    for mask in product((0, 1), repeat=2):
        clean = 1 / len(validation) if mask == (0, 0) else 0.0
        perturbed = math.prod(reference_input_flip if bit else 1 - reference_input_flip
                              for bit in mask) / len(validation)
        if clean or perturbed:
            masks.append((mask, clean, perturbed))
    for example in validation:
        if example.action not in model.labels:
            raise ValueError("validation action is outside model labels")
        for mask, clean, perturbed in masks:
            changed = {field: DOMAINS[field][1 - DOMAINS[field].index(getattr(example.state, field))]
                       for field, flip in zip(FEATURE_NAMES[:2], mask) if flip}
            observed = replace(example, state=replace(example.state, **changed)) if changed else example
            probability = model.predict_proba(observed)[example.action]
            if not 0 < probability <= 1:
                raise ValueError("correct-label probabilities must lie in (0, 1]")
            probabilities.append(probability)
            clean_weights.append(clean)
            perturbed_weights.append(perturbed)
    return ConfidencePathCache(tuple(probabilities), tuple(clean_weights),
                               tuple(perturbed_weights), len(model.labels))


def _validate_cache(cache: ConfidencePathCache) -> None:
    if type(cache.n_labels) is not int or cache.n_labels < 1:
        raise ValueError("n_labels must be a positive integer")
    if (not cache.probabilities or len(cache.probabilities) != len(cache.clean_weights)
            or len(cache.probabilities) != len(cache.perturbed_weights)
            or any(not 0 < value <= 1 for value in cache.probabilities)):
        raise ValueError("cache requires matching nonempty weights and positive probabilities")
    for weights in (cache.clean_weights, cache.perturbed_weights):
        if (any(not math.isfinite(weight) or weight < 0 for weight in weights)
                or not math.isclose(math.fsum(weights), 1.0, rel_tol=0, abs_tol=1e-12)):
            raise ValueError("each cache weight distribution must be nonnegative and sum to one")


def solve_confidence_path(
    cache: ConfidencePathCache, beta_grid: Sequence[float] = BETA_GRID,
    tolerance: float = 1e-6, max_bisections: int = 30,
) -> list[ConfidencePathPoint]:
    """Solve each fixed beta by reweighting cached probabilities, without prediction.

    Returned clean and reference objectives use the same empirical records as
    the mixture fit. Points are returned in increasing beta order.
    """
    _validate_cache(cache)
    betas = tuple(beta_grid)
    if not betas or len(set(betas)) != len(betas) or any(not 0 <= beta <= 1 for beta in betas):
        raise ValueError("beta_grid must contain distinct values in [0, 1]")
    clean_cache = tuple(zip(cache.probabilities, cache.clean_weights))
    reference_cache = tuple(zip(cache.probabilities, cache.perturbed_weights))
    path = []
    for beta in sorted(betas):
        mixture = [(probability, (1 - beta) * clean + beta * perturbed)
                   for probability, clean, perturbed in zip(
                       cache.probabilities, cache.clean_weights, cache.perturbed_weights)]
        solution = solve_shrinkage(mixture, cache.n_labels, tolerance, max_bisections)
        path.append(ConfidencePathPoint(
            beta=beta, shrinkage=solution.shrinkage, iterations=solution.iterations,
            objective=solution.objective, bracket_width=solution.bracket_width,
            clean_objective=confidence_objective(clean_cache, cache.n_labels, solution.shrinkage),
            reference_objective=confidence_objective(reference_cache, cache.n_labels, solution.shrinkage),
        ))
    return path


def select_budget(
    path: Sequence[ConfidencePathPoint], budget: float = 0.01,
) -> ConfidencePathPoint:
    """Select the largest grid beta within an empirical clean-NLL budget.

    The reference is the beta-zero path point, including its fitted shrinkage.
    This is a finite-grid validation rule, not a population-risk constraint.
    """
    if not math.isfinite(budget) or budget < 0:
        raise ValueError("budget must be finite and nonnegative")
    if (not path or len({point.beta for point in path}) != len(path)
            or any(not 0 <= point.beta <= 1 or not math.isfinite(point.clean_objective)
                   for point in path)):
        raise ValueError("path requires unique valid betas and finite clean objectives")
    baseline = next((point for point in path if point.beta == 0), None)
    if baseline is None:
        raise ValueError("budget selection requires a beta-zero baseline")
    feasible = [point for point in path if point.clean_objective <= baseline.clean_objective + budget]
    return max(feasible, key=lambda point: point.beta)
