from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Hashable, Protocol

from .schema import Example, Prediction, State


class ProbabilisticModel(Protocol):
    name: str

    def fit(self, examples: list[Example]) -> None:
        ...

    def predict_proba(self, example: Example) -> dict[str, float]:
        ...


def normalize_counts(counts: Counter[str], labels: list[str], alpha: float = 1.0) -> dict[str, float]:
    denominator = sum(counts.values()) + alpha * len(labels)
    if denominator <= 0:
        uniform = 1.0 / len(labels)
        return {label: uniform for label in labels}
    return {label: (counts.get(label, 0) + alpha) / denominator for label in labels}


def predict_from_probabilities(example: Example, probabilities: dict[str, float]) -> Prediction:
    predicted, confidence = max(probabilities.items(), key=lambda pair: (pair[1], pair[0]))
    return Prediction(
        truth=example.action,
        predicted=predicted,
        confidence=confidence,
        probabilities=probabilities,
        trace_id=example.trace_id,
        step_index=example.step_index,
    )


class CountModelBase:
    name = "count_model"

    def __init__(self, labels: list[str] | None = None, alpha: float = 1.0) -> None:
        self.labels = labels or []
        self.alpha = alpha
        self.global_counts: Counter[str] = Counter()

    def fit(self, examples: list[Example]) -> None:
        if not self.labels:
            self.labels = sorted({example.action for example in examples})
        self.global_counts = Counter(example.action for example in examples)

    def fallback_proba(self) -> dict[str, float]:
        return normalize_counts(self.global_counts, self.labels, self.alpha)

    def predict(self, example: Example) -> Prediction:
        return predict_from_probabilities(example, self.predict_proba(example))


class MajorityActionModel(CountModelBase):
    name = "majority"

    def predict_proba(self, example: Example) -> dict[str, float]:
        return self.fallback_proba()


class BigramActionModel(CountModelBase):
    name = "bigram_previous_tool"

    def __init__(self, labels: list[str] | None = None, alpha: float = 1.0) -> None:
        super().__init__(labels, alpha)
        self.counts_by_previous_tool: defaultdict[str, Counter[str]] = defaultdict(Counter)

    def fit(self, examples: list[Example]) -> None:
        super().fit(examples)
        self.counts_by_previous_tool = defaultdict(Counter)
        for example in examples:
            self.counts_by_previous_tool[example.state.previous_tool_type][example.action] += 1

    def predict_proba(self, example: Example) -> dict[str, float]:
        counts = self.counts_by_previous_tool.get(example.state.previous_tool_type)
        if not counts:
            return self.fallback_proba()
        return normalize_counts(counts, self.labels, self.alpha)


class StateActionModel(CountModelBase):
    name = "state_markov"

    def __init__(self, labels: list[str] | None = None, alpha: float = 1.0) -> None:
        super().__init__(labels, alpha)
        self.counts_by_state: defaultdict[tuple[str, str, str, str, str, str], Counter[str]] = defaultdict(Counter)
        self.state_totals: Counter[tuple[str, str, str, str, str, str]] = Counter()

    def fit(self, examples: list[Example]) -> None:
        super().fit(examples)
        self.counts_by_state = defaultdict(Counter)
        self.state_totals = Counter()
        for example in examples:
            key = example.state.key()
            self.counts_by_state[key][example.action] += 1
            self.state_totals[key] += 1

    def predict_proba(self, example: Example) -> dict[str, float]:
        counts = self.counts_by_state.get(example.state.key())
        if not counts:
            return self.fallback_proba()
        return normalize_counts(counts, self.labels, self.alpha)

    def probabilities_by_state(self) -> list[tuple[tuple[str, str, str, str, str, str], int, dict[str, float]]]:
        rows = []
        for key, counts in self.counts_by_state.items():
            rows.append((key, self.state_totals[key], normalize_counts(counts, self.labels, self.alpha)))
        return sorted(rows, key=lambda row: (-row[1], row[0]))


class SecondOrderStateModel(StateActionModel):
    name = "second_order_state"

    def __init__(self, labels: list[str] | None = None, alpha: float = 1.0) -> None:
        super().__init__(labels, alpha)
        self.counts_by_pair: defaultdict[tuple[Hashable, Hashable], Counter[str]] = defaultdict(Counter)
        self.state_backoff = StateActionModel(labels, alpha)

    def fit(self, examples: list[Example]) -> None:
        super().fit(examples)
        self.state_backoff = StateActionModel(self.labels, self.alpha)
        self.state_backoff.fit(examples)
        self.counts_by_pair = defaultdict(Counter)
        for example in examples:
            if example.previous_state is None:
                continue
            key = (example.previous_state.key(), example.state.key())
            self.counts_by_pair[key][example.action] += 1

    def predict_proba(self, example: Example) -> dict[str, float]:
        if example.previous_state is not None:
            key = (example.previous_state.key(), example.state.key())
            counts = self.counts_by_pair.get(key)
            if counts:
                return normalize_counts(counts, self.labels, self.alpha)
        return self.state_backoff.predict_proba(example)


def entropy(probabilities: dict[str, float]) -> float:
    return -sum(prob * math.log2(prob) for prob in probabilities.values() if prob > 0)

