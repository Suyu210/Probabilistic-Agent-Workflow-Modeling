"""One-dimensional confidence shrinkage from weighted validation observations."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import product
from typing import Sequence

from .regularization_experiment import DOMAINS, FEATURE_NAMES
from .schema import Example


class ShrunkModel:
    """Mix a fixed predictor with its uniform action distribution."""

    def __init__(self, base, shrinkage: float) -> None:
        if not 0 <= shrinkage <= 1:
            raise ValueError("shrinkage must lie in [0, 1]")
        if not base.labels or len(set(base.labels)) != len(base.labels):
            raise ValueError("base labels must be nonempty and unique")
        self.base, self.shrinkage = base, shrinkage

    @property
    def labels(self):
        return self.base.labels

    def predict_proba(self, example: Example) -> dict[str, float]:
        probabilities = self.base.predict_proba(example)
        uniform = 1 / len(self.labels)
        return {label: (1 - self.shrinkage) * probabilities[label] + self.shrinkage * uniform
                for label in self.labels}


def build_confidence_cache(
    model, validation: list[Example], mix_weight: float, reference_input_flip: float,
) -> list[tuple[float, float]]:
    """Cache correct-label probabilities and normalized augmentation weights.

    Recorded labels remain unchanged. Four binary masks flip the two potential
    signal fields; the original observation and zero-mask weights are combined.
    This is one weighted empirical objective, not additional independent data.
    """
    if not validation:
        raise ValueError("validation must be nonempty")
    if not 0 <= mix_weight <= 1:
        raise ValueError("mix_weight must lie in [0, 1]")
    if not 0 <= reference_input_flip < 0.5:
        raise ValueError("reference_input_flip must lie in [0, 0.5)")
    masks = []
    for mask in product((0, 1), repeat=2):
        weight = mix_weight * math.prod(reference_input_flip if bit else 1 - reference_input_flip
                                       for bit in mask)
        if mask == (0, 0):
            weight += 1 - mix_weight
        if weight:
            masks.append((mask, weight / len(validation)))
    cache = []
    for example in validation:
        if example.action not in model.labels:
            raise ValueError("validation action is outside model labels")
        for mask, weight in masks:
            changed = {field: DOMAINS[field][1 - DOMAINS[field].index(getattr(example.state, field))]
                       for field, flip in zip(FEATURE_NAMES[:2], mask) if flip}
            observed = replace(example, state=replace(example.state, **changed)) if changed else example
            probability = model.predict_proba(observed)[example.action]
            if not 0 < probability <= 1:
                raise ValueError("correct-label probabilities must lie in (0, 1]")
            cache.append((probability, weight))
    return cache


def _validated_cache(cache, n_labels):
    if type(n_labels) is not int or n_labels < 1:
        raise ValueError("n_labels must be a positive integer")
    items = tuple(cache)
    if not items or any(not 0 < p <= 1 or not math.isfinite(w) or w < 0 for p, w in items):
        raise ValueError("cache requires positive probabilities and finite nonnegative weights")
    if math.fsum(weight for _, weight in items) <= 0:
        raise ValueError("cache must have positive total weight")
    return items


def _objective(cache, uniform, shrinkage):
    return -math.fsum(weight * math.log((1 - shrinkage) * probability + shrinkage * uniform)
                      for probability, weight in cache if weight)


def _derivative(cache, uniform, shrinkage):
    return -math.fsum(weight * (uniform - probability)
                      / ((1 - shrinkage) * probability + shrinkage * uniform)
                      for probability, weight in cache if weight)


def confidence_objective(cache, n_labels: int, shrinkage: float) -> float:
    """Weighted NLL for a supplied shrinkage coefficient."""
    if not 0 <= shrinkage <= 1:
        raise ValueError("shrinkage must lie in [0, 1]")
    return _objective(_validated_cache(cache, n_labels), 1 / n_labels, shrinkage)


def confidence_derivative(cache, n_labels: int, shrinkage: float) -> float:
    """First derivative of the weighted NLL with respect to shrinkage."""
    if not 0 <= shrinkage <= 1:
        raise ValueError("shrinkage must lie in [0, 1]")
    return _derivative(_validated_cache(cache, n_labels), 1 / n_labels, shrinkage)


@dataclass(frozen=True)
class ShrinkageSolution:
    shrinkage: float
    iterations: int
    objective: float
    bracket_width: float


def solve_shrinkage(
    cache: Sequence[tuple[float, float]], n_labels: int,
    tolerance: float = 1e-6, max_bisections: int = 30,
) -> ShrinkageSolution:
    """Solve the convex scalar objective by endpoint checks and derivative bisection.

    Flat objectives choose zero. A returned interior midpoint has a bracket no
    wider than the requested tolerance; inadequate iteration budgets raise.
    """
    items = _validated_cache(cache, n_labels)
    if not math.isfinite(tolerance) or not 0 < tolerance < 1:
        raise ValueError("tolerance must lie in (0, 1)")
    if type(max_bisections) is not int or max_bisections < 0:
        raise ValueError("max_bisections must be a nonnegative integer")
    uniform = 1 / n_labels
    if _derivative(items, uniform, 0) >= 0:
        return ShrinkageSolution(0.0, 0, _objective(items, uniform, 0), 0.0)
    if _derivative(items, uniform, 1) <= 0:
        return ShrinkageSolution(1.0, 0, _objective(items, uniform, 1), 0.0)
    low, high, iterations = 0.0, 1.0, 0
    while high - low > tolerance and iterations < max_bisections:
        midpoint = (low + high) / 2
        derivative = _derivative(items, uniform, midpoint)
        iterations += 1
        if derivative == 0:
            return ShrinkageSolution(midpoint, iterations, _objective(items, uniform, midpoint), 0.0)
        if derivative < 0:
            low = midpoint
        else:
            high = midpoint
    if high - low > tolerance:
        raise RuntimeError("max_bisections insufficient to reach the requested bracket tolerance")
    midpoint = (low + high) / 2
    return ShrinkageSolution(midpoint, iterations, _objective(items, uniform, midpoint), high - low)
