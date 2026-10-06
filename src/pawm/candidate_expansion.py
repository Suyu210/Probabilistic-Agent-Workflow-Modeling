"""Training-only expansion of a penalty path before held-out selection.

At each complexity reached by the original path, retain up to ``top_k``
training-loss leaders. Validation is scored only after this shortlist is fixed.
"""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import combinations
from typing import Mapping, Sequence

from .schema import Example
from .state_regularization import (
    CandidateFit, ProjectedStateModel, choose_penalized, evaluate_model,
)


def training_nll_from_counts(model: ProjectedStateModel) -> float:
    """Mean fitted-sample log loss, computed from sufficient counts only.

    Unobserved states and actions contribute zero. Re-fitting the model replaces
    the counts, so this always describes its most recent fitting sample.
    """
    n_train = sum(sum(counts.values()) for counts in model.counts_by_state.values())
    if n_train == 0:
        raise ValueError("training loss requires a nonempty fitted sample")
    losses = []
    for counts in model.counts_by_state.values():
        denominator = sum(counts.values()) + model.alpha * len(model.labels)
        losses.extend(-count * math.log((count + model.alpha) / denominator)
                      for count in counts.values() if count)
    return math.fsum(losses) / n_train


def fit_training_candidates(
    train: list[Example],
    feature_names: Sequence[str],
    domains: Mapping[str, tuple[str, ...]],
    labels: list[str],
    alpha: float = 1.0,
    score_training: bool = True,
) -> list[CandidateFit]:
    """Fit the full subset bank without accepting or inspecting validation data.

    Unavailable validation losses are infinity. When training scoring is not
    needed (direct validation selection), its explicit sentinel is NaN.
    """
    if not train:
        raise ValueError("train must be nonempty")
    features = tuple(sorted(feature_names))
    ProjectedStateModel(features, domains, labels, alpha)
    candidates = []
    for size in range(len(features) + 1):
        for subset in combinations(features, size):
            model = ProjectedStateModel(subset, domains, labels, alpha)
            model.fit(train)
            candidates.append(CandidateFit(
                features=subset, complexity=model.complexity, model=model,
                train_nll=training_nll_from_counts(model) if score_training else math.nan,
                validation_nll=math.inf,
            ))
    return candidates


def penalty_shortlist(
    candidates: Sequence[CandidateFit],
    coefficients: Sequence[float],
    n_train: int,
    top_k: int = 1,
) -> list[CandidateFit]:
    """Retain training-loss leaders only at complexities visited by the path.

    Validation losses play no role. The result is deterministic, with increasing
    complexity and then lexicographic feature tuples. For a fixed candidate
    bank, increasing ``top_k`` yields nested shortlists.
    """
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if not candidates or not coefficients:
        raise ValueError("candidates and coefficients must be nonempty")
    if any(not math.isfinite(item.train_nll) for item in candidates):
        raise ValueError("all candidates require finite training losses")
    visited = {choose_penalized(candidates, value, n_train).complexity
               for value in coefficients}
    shortlist = []
    for complexity in sorted(visited):
        group = (item for item in candidates if item.complexity == complexity)
        shortlist.extend(sorted(group, key=lambda item: (item.train_nll, item.features))[:top_k])
    return sorted(shortlist, key=lambda item: (item.complexity, item.features))


def score_validation(
    candidates: Sequence[CandidateFit], validation: list[Example],
) -> list[CandidateFit]:
    """Score a frozen shortlist without modifying its original candidate bank."""
    if not candidates or not validation:
        raise ValueError("candidates and validation must be nonempty")
    return [replace(item, validation_nll=evaluate_model(item.model, validation)["nll"])
            for item in candidates]
