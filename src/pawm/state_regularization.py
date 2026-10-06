"""Finite state projections with explicit model size and held-out selection."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Mapping, Sequence

from .models import normalize_counts
from .schema import Example, State


class ProjectedStateModel:
    """Laplace-smoothed action counts for a predeclared state projection.

    Domains and action labels are fixed before fitting. Unobserved projected
    states use the symmetric prior (uniform), with no global-count fallback.
    """

    name = "projected_state"

    def __init__(
        self,
        features: tuple[str, ...],
        domains: Mapping[str, tuple[str, ...]],
        labels: list[str],
        alpha: float = 1.0,
    ) -> None:
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        if not labels or len(set(labels)) != len(labels) or any(not label for label in labels):
            raise ValueError("labels must be nonempty and unique")
        if len(set(features)) != len(features):
            raise ValueError("features must be unique")
        for field, values in domains.items():
            if field not in State.__dataclass_fields__:
                raise ValueError(f"unknown State field: {field}")
            if not values or len(set(values)) != len(values) or any(not value for value in values):
                raise ValueError(f"domain must be nonempty and unique: {field}")
        if any(field not in domains for field in features):
            raise ValueError("each selected field needs a declared domain")
        self.features = tuple(features)
        self.domains = {field: tuple(values) for field, values in domains.items()}
        self.labels = list(labels)
        self.alpha = alpha
        self.counts_by_state: dict[tuple[str, ...], Counter[str]] = {}

    @property
    def complexity(self) -> int:
        """Full Cartesian parameter count, including unobserved states."""
        return math.prod(len(self.domains[field]) for field in self.features) * (len(self.labels) - 1)

    def _key(self, example: Example) -> tuple[str, ...]:
        values = tuple(getattr(example.state, field) for field in self.features)
        for field, value in zip(self.features, values):
            if value not in self.domains[field]:
                raise ValueError(f"value outside declared domain for {field}: {value}")
        return values

    def fit(self, examples: list[Example]) -> None:
        counts: dict[tuple[str, ...], Counter[str]] = {}
        for example in examples:
            if example.action not in self.labels:
                raise ValueError(f"action outside declared catalog: {example.action}")
            counts.setdefault(self._key(example), Counter())[example.action] += 1
        self.counts_by_state = counts

    def predict_proba(self, example: Example) -> dict[str, float]:
        counts = self.counts_by_state.get(self._key(example), Counter())
        return normalize_counts(counts, self.labels, self.alpha)


@dataclass(frozen=True)
class CandidateFit:
    features: tuple[str, ...]
    complexity: int
    model: ProjectedStateModel
    train_nll: float
    validation_nll: float


def evaluate_model(model: ProjectedStateModel, examples: list[Example]) -> dict[str, float]:
    """Mean natural-log loss and accuracy; probability ties use label order."""
    if not examples:
        raise ValueError("evaluation requires at least one example")
    loss = 0.0
    correct = 0
    for example in examples:
        if example.action not in model.labels:
            raise ValueError(f"action outside declared catalog: {example.action}")
        probabilities = model.predict_proba(example)
        loss -= math.log(probabilities[example.action])
        correct += max(model.labels, key=probabilities.__getitem__) == example.action
    return {"nll": loss / len(examples), "accuracy": correct / len(examples)}


def fit_candidates(
    train: list[Example],
    validation: list[Example],
    feature_names: Sequence[str],
    domains: Mapping[str, tuple[str, ...]],
    labels: list[str],
    alpha: float = 1.0,
) -> list[CandidateFit]:
    """Fit every feature subset, including the empty (global) projection."""
    if not train or not validation:
        raise ValueError("train and validation must both be nonempty")
    features = tuple(sorted(feature_names))
    # Validate the full specification even when the only candidate is global.
    ProjectedStateModel(features, domains, labels, alpha)
    candidates = []
    for size in range(len(features) + 1):
        for subset in combinations(features, size):
            model = ProjectedStateModel(subset, domains, labels, alpha)
            model.fit(train)
            candidates.append(CandidateFit(
                features=subset,
                complexity=model.complexity,
                model=model,
                train_nll=evaluate_model(model, train)["nll"],
                validation_nll=evaluate_model(model, validation)["nll"],
            ))
    return candidates


def choose_penalized(
    candidates: Sequence[CandidateFit], coefficient: float, n_train: int
) -> CandidateFit:
    """Minimize train NLL + coefficient * full parameter count / n_train."""
    if not candidates:
        raise ValueError("at least one candidate is required")
    if n_train <= 0 or not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError("n_train must be positive and coefficient finite and nonnegative")
    return min(candidates, key=lambda item: (
        item.train_nll + coefficient * item.complexity / n_train,
        item.complexity,
        item.features,
    ))


def choose_validation(candidates: Sequence[CandidateFit]) -> CandidateFit:
    """Direct validation selection, a control for penalized selection."""
    if not candidates:
        raise ValueError("at least one candidate is required")
    return min(candidates, key=lambda item: (
        item.validation_nll, item.complexity, item.features,
    ))


def choose_regularization(
    candidates: Sequence[CandidateFit], coefficients: Sequence[float], n_train: int
) -> tuple[CandidateFit, float]:
    """Select the penalty coefficient by validation NLL, never by test data."""
    if not coefficients:
        raise ValueError("at least one coefficient is required")
    choices = [(choose_penalized(candidates, value, n_train), value) for value in coefficients]
    return min(choices, key=lambda pair: (
        pair[0].validation_nll, pair[0].complexity, pair[1], pair[0].features,
    ))
