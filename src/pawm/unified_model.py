from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math

from .dag_model import DAGWorkflowModel
from .models import CountModelBase, StateActionModel, normalize_counts
from .schema import Example


StateKey = tuple[str, str, str, str, str, str]
PrefixKey = tuple[str, tuple[str, ...]]
JointKey = tuple[StateKey, str, tuple[str, ...]]


@dataclass(frozen=True)
class ContextStability:
    state: StateKey
    task_type: str
    prefix: tuple[str, ...]
    support: int
    top_action: str
    confidence: float
    entropy: float


def blend_distributions(weighted: list[tuple[float, dict[str, float]]], labels: list[str]) -> dict[str, float]:
    blended = {label: 0.0 for label in labels}
    total_weight = sum(weight for weight, _ in weighted if weight > 0)
    if total_weight <= 0:
        uniform = 1.0 / len(labels)
        return {label: uniform for label in labels}
    for weight, distribution in weighted:
        if weight <= 0:
            continue
        for label in labels:
            blended[label] += (weight / total_weight) * distribution.get(label, 0.0)
    normalizer = sum(blended.values())
    if normalizer <= 0:
        uniform = 1.0 / len(labels)
        return {label: uniform for label in labels}
    return {label: value / normalizer for label, value in blended.items()}


class StateConditionedWorkflowGraphModel(CountModelBase):
    """Unified state-conditioned workflow graph model.

    The model estimates P(action | state, workflow-prefix) and backs off to the
    existing state model, DAG prefix model, and global prior when the joint
    state-prefix context is sparse.
    """

    name = "state_conditioned_workflow_graph"

    def __init__(
        self,
        labels: list[str] | None = None,
        alpha: float = 0.5,
        max_depth: int = 4,
        min_joint_support: int = 2,
    ) -> None:
        super().__init__(labels=labels, alpha=alpha)
        self.max_depth = max_depth
        self.min_joint_support = min_joint_support
        self.counts_by_joint: defaultdict[JointKey, Counter[str]] = defaultdict(Counter)
        self.joint_totals: Counter[JointKey] = Counter()
        self.state_backoff = StateActionModel(labels, alpha)
        self.prefix_backoff = DAGWorkflowModel(labels, alpha, max_depth=max_depth)

    def fit(self, examples: list[Example]) -> None:
        super().fit(examples)
        self.counts_by_joint = defaultdict(Counter)
        self.joint_totals = Counter()
        self.state_backoff = StateActionModel(self.labels, self.alpha)
        self.prefix_backoff = DAGWorkflowModel(self.labels, self.alpha, self.max_depth)
        self.state_backoff.fit(examples)
        self.prefix_backoff.fit(examples)

        for example in examples:
            state_key = example.state.key()
            task_type = example.state.task_type
            history = example.history[-self.max_depth :]
            max_available_depth = min(self.max_depth, len(history))
            for depth in range(max_available_depth, -1, -1):
                prefix = history[-depth:] if depth else ()
                key = (state_key, task_type, prefix)
                self.counts_by_joint[key][example.action] += 1
                self.joint_totals[key] += 1

    def _best_joint_context(self, example: Example) -> tuple[JointKey | None, Counter[str] | None]:
        state_key = example.state.key()
        task_type = example.state.task_type
        history = example.history[-self.max_depth :]
        max_available_depth = min(self.max_depth, len(history))
        fallback: tuple[JointKey, Counter[str]] | None = None
        for depth in range(max_available_depth, -1, -1):
            prefix = history[-depth:] if depth else ()
            key = (state_key, task_type, prefix)
            counts = self.counts_by_joint.get(key)
            if not counts:
                continue
            if self.joint_totals[key] >= self.min_joint_support:
                return key, counts
            if fallback is None:
                fallback = (key, counts)
        if fallback is not None:
            return fallback
        return None, None

    def predict_proba(self, example: Example) -> dict[str, float]:
        joint_key, joint_counts = self._best_joint_context(example)
        state_distribution = self.state_backoff.predict_proba(example)
        prefix_distribution = self.prefix_backoff.predict_proba(example)
        global_distribution = self.fallback_proba()

        if joint_counts is None or joint_key is None:
            return blend_distributions(
                [
                    (0.0, global_distribution),
                    (0.55, state_distribution),
                    (0.35, prefix_distribution),
                    (0.10, global_distribution),
                ],
                self.labels,
            )

        support = self.joint_totals[joint_key]
        joint_distribution = normalize_counts(joint_counts, self.labels, self.alpha)
        if support >= self.min_joint_support:
            weights = [
                (0.62, joint_distribution),
                (0.23, state_distribution),
                (0.12, prefix_distribution),
                (0.03, global_distribution),
            ]
        else:
            weights = [
                (0.35, joint_distribution),
                (0.35, state_distribution),
                (0.25, prefix_distribution),
                (0.05, global_distribution),
            ]
        return blend_distributions(weights, self.labels)

    def joint_support(self, example: Example) -> int:
        key, _ = self._best_joint_context(example)
        if key is None:
            return 0
        return self.joint_totals[key]

    def matched_depth(self, example: Example) -> int:
        key, _ = self._best_joint_context(example)
        if key is None:
            return -1
        return len(key[2])

    def context_stability_rows(self, top_n: int = 50) -> list[ContextStability]:
        rows: list[ContextStability] = []
        for key, counts in self.counts_by_joint.items():
            support = self.joint_totals[key]
            probabilities = normalize_counts(counts, self.labels, self.alpha)
            top_action, confidence = max(probabilities.items(), key=lambda pair: (pair[1], pair[0]))
            entropy = -sum(prob * math.log2(prob) for prob in probabilities.values() if prob > 0)
            rows.append(
                ContextStability(
                    state=key[0],
                    task_type=key[1],
                    prefix=key[2],
                    support=support,
                    top_action=top_action,
                    confidence=confidence,
                    entropy=entropy,
                )
            )
        rows.sort(key=lambda row: (-row.support, row.entropy, -row.confidence, row.task_type, row.prefix))
        return rows[:top_n]


class CascadeStateDagModel(CountModelBase):
    """Two-stage cascade baseline: state decision, DAG decision, conflict rule."""

    name = "cascade_state_dag"

    def __init__(
        self,
        labels: list[str] | None = None,
        alpha: float = 0.5,
        max_depth: int = 4,
        state_confidence_gate: float = 0.70,
        dag_confidence_gate: float = 0.70,
    ) -> None:
        super().__init__(labels=labels, alpha=alpha)
        self.max_depth = max_depth
        self.state_confidence_gate = state_confidence_gate
        self.dag_confidence_gate = dag_confidence_gate
        self.state_model = StateActionModel(labels, alpha)
        self.dag_model = DAGWorkflowModel(labels, alpha, max_depth=max_depth)

    def fit(self, examples: list[Example]) -> None:
        super().fit(examples)
        self.state_model = StateActionModel(self.labels, self.alpha)
        self.dag_model = DAGWorkflowModel(self.labels, self.alpha, self.max_depth)
        self.state_model.fit(examples)
        self.dag_model.fit(examples)

    def predict_proba(self, example: Example) -> dict[str, float]:
        state_distribution = self.state_model.predict_proba(example)
        dag_distribution = self.dag_model.predict_proba(example)
        global_distribution = self.fallback_proba()
        state_action, state_confidence = max(state_distribution.items(), key=lambda pair: (pair[1], pair[0]))
        dag_action, dag_confidence = max(dag_distribution.items(), key=lambda pair: (pair[1], pair[0]))

        if state_action == dag_action:
            return blend_distributions(
                [(0.60, state_distribution), (0.35, dag_distribution), (0.05, global_distribution)],
                self.labels,
            )
        if state_confidence >= self.state_confidence_gate:
            return blend_distributions(
                [(0.78, state_distribution), (0.17, dag_distribution), (0.05, global_distribution)],
                self.labels,
            )
        if dag_confidence >= self.dag_confidence_gate:
            return blend_distributions(
                [(0.20, state_distribution), (0.75, dag_distribution), (0.05, global_distribution)],
                self.labels,
            )
        return blend_distributions(
            [(0.48, state_distribution), (0.47, dag_distribution), (0.05, global_distribution)],
            self.labels,
        )
