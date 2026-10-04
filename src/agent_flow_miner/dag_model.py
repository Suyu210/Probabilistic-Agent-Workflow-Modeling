from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from .models import CountModelBase, normalize_counts
from .schema import Example


ContextKey = tuple[str, tuple[str, ...]]


@dataclass(frozen=True)
class DAGEdge:
    task_type: str
    source: tuple[str, ...]
    action: str
    target: tuple[str, ...]
    count: int
    probability: float


class DAGWorkflowModel(CountModelBase):
    """Predict next tools from a mined action-prefix workflow DAG.

    Nodes are bounded action-history prefixes within a task type. Edges append
    one next action, so the graph is acyclic by construction when visualized
    over increasing prefix length. Prediction uses the longest observed suffix
    of the current trace history and backs off to shorter suffixes, then global
    action frequencies.
    """

    name = "dag_workflow_graph"

    def __init__(
        self,
        labels: list[str] | None = None,
        alpha: float = 0.5,
        max_depth: int = 4,
    ) -> None:
        super().__init__(labels=labels, alpha=alpha)
        self.max_depth = max_depth
        self.counts_by_context: defaultdict[ContextKey, Counter[str]] = defaultdict(Counter)
        self.edge_counts: Counter[tuple[str, tuple[str, ...], str, tuple[str, ...]]] = Counter()
        self.context_totals: Counter[ContextKey] = Counter()

    def fit(self, examples: list[Example]) -> None:
        super().fit(examples)
        self.counts_by_context = defaultdict(Counter)
        self.edge_counts = Counter()
        self.context_totals = Counter()

        for example in examples:
            task_type = example.state.task_type
            history = example.history[-self.max_depth :]
            max_available_depth = min(self.max_depth, len(history))
            for depth in range(max_available_depth, -1, -1):
                source = history[-depth:] if depth else ()
                key = (task_type, source)
                self.counts_by_context[key][example.action] += 1
                self.context_totals[key] += 1
                if depth < self.max_depth:
                    target = source + (example.action,)
                    self.edge_counts[(task_type, source, example.action, target)] += 1

    def _best_context(self, example: Example) -> tuple[ContextKey | None, Counter[str] | None]:
        task_type = example.state.task_type
        history = example.history[-self.max_depth :]
        max_available_depth = min(self.max_depth, len(history))
        for depth in range(max_available_depth, -1, -1):
            source = history[-depth:] if depth else ()
            key = (task_type, source)
            counts = self.counts_by_context.get(key)
            if counts:
                return key, counts
        return None, None

    def predict_proba(self, example: Example) -> dict[str, float]:
        _, counts = self._best_context(example)
        if not counts:
            return self.fallback_proba()
        return normalize_counts(counts, self.labels, self.alpha)

    def predict_context_proba(self, task_type: str, source: tuple[str, ...]) -> dict[str, float]:
        counts = self.counts_by_context.get((task_type, source))
        if not counts:
            return self.fallback_proba()
        return normalize_counts(counts, self.labels, self.alpha)

    def matched_depth(self, example: Example) -> int:
        key, _ = self._best_context(example)
        if key is None:
            return -1
        return len(key[1])

    def dag_edges(self, min_count: int = 2, top_n: int | None = None) -> list[DAGEdge]:
        rows: list[DAGEdge] = []
        for (task_type, source, action, target), count in self.edge_counts.items():
            if count < min_count:
                continue
            total = self.context_totals[(task_type, source)]
            probability = count / total if total else 0.0
            rows.append(
                DAGEdge(
                    task_type=task_type,
                    source=source,
                    action=action,
                    target=target,
                    count=count,
                    probability=probability,
                )
            )
        rows.sort(key=lambda row: (-row.count, -row.probability, row.task_type, row.source, row.action))
        return rows[:top_n] if top_n is not None else rows
