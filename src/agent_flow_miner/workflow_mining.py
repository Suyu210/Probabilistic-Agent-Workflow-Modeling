from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from dataclasses import replace

from .dag_model import DAGWorkflowModel
from .schema import Example


@dataclass(frozen=True)
class SubworkflowCandidate:
    """A reusable action sequence mined from the workflow DAG."""

    task_type: str
    sequence: tuple[str, ...]
    length: int
    occurrence_count: int
    trace_support: int
    path_probability: float
    min_step_probability: float
    success_rate: float
    mean_tokens_per_occurrence: float
    saved_steps_per_use: int
    value_score: float


@dataclass(frozen=True)
class WorkflowRecommendation:
    """A DAG-proposed future macro from one trace position."""

    actions: tuple[str, ...]
    step_probabilities: tuple[float, ...]
    path_probability: float
    min_step_probability: float
    matched_depth: int


def examples_by_trace(examples: list[Example]) -> dict[str, list[Example]]:
    grouped: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        grouped[example.trace_id].append(example)
    return {
        trace_id: sorted(rows, key=lambda row: row.step_index)
        for trace_id, rows in sorted(grouped.items())
    }


def _sequence_occurrence_stats(
    examples: list[Example], task_type: str, sequence: tuple[str, ...]
) -> dict[str, float | int]:
    occurrence_count = 0
    trace_ids: set[str] = set()
    total_tokens = 0
    successful_occurrences = 0

    for trace_id, rows in examples_by_trace(examples).items():
        actions = [row.action for row in rows]
        for index in range(0, len(actions) - len(sequence) + 1):
            window = rows[index : index + len(sequence)]
            if window[0].state.task_type != task_type:
                continue
            if tuple(actions[index : index + len(sequence)]) != sequence:
                continue
            occurrence_count += 1
            trace_ids.add(trace_id)
            total_tokens += sum(row.cost_tokens for row in window)
            if all(row.success for row in window):
                successful_occurrences += 1

    return {
        "occurrence_count": occurrence_count,
        "trace_support": len(trace_ids),
        "success_rate": successful_occurrences / occurrence_count if occurrence_count else 0.0,
        "mean_tokens_per_occurrence": total_tokens / occurrence_count if occurrence_count else 0.0,
    }


def _path_probabilities(
    model: DAGWorkflowModel, task_type: str, sequence: tuple[str, ...]
) -> tuple[float, ...]:
    if len(sequence) <= 1:
        source: tuple[str, ...] = ()
        actions = sequence
    else:
        source = (sequence[0],)
        actions = sequence[1:]

    probabilities: list[float] = []
    for action in actions:
        counts = model.counts_by_context.get((task_type, source))
        if not counts:
            return ()
        distribution = model.predict_context_proba(task_type, source)
        probabilities.append(distribution.get(action, 0.0))
        source = (source + (action,))[-model.max_depth :]
    return tuple(probabilities)


def mine_reusable_subworkflows(
    model: DAGWorkflowModel,
    examples: list[Example],
    min_length: int = 2,
    max_length: int | None = None,
    min_occurrences: int = 3,
    min_step_probability: float = 0.55,
    top_n: int = 50,
) -> list[SubworkflowCandidate]:
    """Discover reusable DAG paths with enough support and local stability."""

    max_length = max_length or model.max_depth
    seen: set[tuple[str, tuple[str, ...]]] = set()
    candidates: list[SubworkflowCandidate] = []

    for edge in model.dag_edges(min_count=min_occurrences):
        sequence = edge.target
        if not (min_length <= len(sequence) <= max_length):
            continue
        key = (edge.task_type, sequence)
        if key in seen:
            continue
        seen.add(key)

        step_probabilities = _path_probabilities(model, edge.task_type, sequence)
        if not step_probabilities or min(step_probabilities) < min_step_probability:
            continue
        stats = _sequence_occurrence_stats(examples, edge.task_type, sequence)
        occurrence_count = int(stats["occurrence_count"])
        if occurrence_count < min_occurrences:
            continue

        success_rate = float(stats["success_rate"])
        saved_steps_per_use = max(0, len(sequence) - 1)
        path_probability = math.prod(step_probabilities)
        value_score = (
            int(stats["trace_support"])
            * saved_steps_per_use
            * min(step_probabilities)
            * max(success_rate, 0.01)
        )
        candidates.append(
            SubworkflowCandidate(
                task_type=edge.task_type,
                sequence=sequence,
                length=len(sequence),
                occurrence_count=occurrence_count,
                trace_support=int(stats["trace_support"]),
                path_probability=path_probability,
                min_step_probability=min(step_probabilities),
                success_rate=success_rate,
                mean_tokens_per_occurrence=float(stats["mean_tokens_per_occurrence"]),
                saved_steps_per_use=saved_steps_per_use,
                value_score=value_score,
            )
        )

    candidates.sort(
        key=lambda row: (
            -row.value_score,
            -row.trace_support,
            -row.length,
            row.task_type,
            row.sequence,
        )
    )
    return candidates[:top_n]


def recommend_dag_workflow(
    model: DAGWorkflowModel,
    example: Example,
    max_length: int = 4,
    min_step_probability: float = 0.65,
) -> WorkflowRecommendation:
    """Roll the DAG forward greedily into a reusable macro candidate."""

    future_history = list(example.history)
    actions: list[str] = []
    probabilities: list[float] = []
    matched_depth = model.matched_depth(example)

    for _ in range(max_length):
        synthetic = replace(example, history=tuple(future_history))
        distribution = model.predict_proba(synthetic)
        action, probability = max(distribution.items(), key=lambda pair: (pair[1], pair[0]))
        if probability < min_step_probability:
            break
        actions.append(action)
        probabilities.append(probability)
        future_history.append(action)

    return WorkflowRecommendation(
        actions=tuple(actions),
        step_probabilities=tuple(probabilities),
        path_probability=math.prod(probabilities) if probabilities else 0.0,
        min_step_probability=min(probabilities) if probabilities else 0.0,
        matched_depth=matched_depth,
    )


def evaluate_dag_workflow_reuse(
    model: DAGWorkflowModel,
    examples: list[Example],
    min_length: int = 2,
    max_length: int = 4,
    min_step_probability: float = 0.65,
) -> dict[str, float | int]:
    """Evaluate online DAG macro reuse with greedy non-overlapping placement."""

    raw_steps = 0
    compressed_units = 0
    proposals = 0
    correct_reuses = 0
    wrong_reuses = 0
    covered_steps = 0
    proposed_steps = 0

    for rows in examples_by_trace(examples).values():
        actions = [row.action for row in rows]
        raw_steps += len(rows)
        index = 0
        while index < len(rows):
            recommendation = recommend_dag_workflow(
                model,
                rows[index],
                max_length=max_length,
                min_step_probability=min_step_probability,
            )
            if len(recommendation.actions) < min_length:
                compressed_units += 1
                index += 1
                continue

            proposed = recommendation.actions
            actual = tuple(actions[index : index + len(proposed)])
            proposals += 1
            proposed_steps += len(proposed)
            compressed_units += 1
            if actual == proposed:
                correct_reuses += 1
                covered_steps += len(proposed)
                index += len(proposed)
            else:
                wrong_reuses += 1
                index += 1

    planner_decisions_saved = max(0, raw_steps - compressed_units)
    return {
        "threshold": min_step_probability,
        "raw_steps": raw_steps,
        "compressed_units": compressed_units,
        "proposals": proposals,
        "correct_reuses": correct_reuses,
        "wrong_reuses": wrong_reuses,
        "reuse_precision": correct_reuses / proposals if proposals else 0.0,
        "false_reuse_rate": wrong_reuses / proposals if proposals else 0.0,
        "proposed_step_rate": proposed_steps / raw_steps if raw_steps else 0.0,
        "correct_step_recall": covered_steps / raw_steps if raw_steps else 0.0,
        "covered_steps": covered_steps,
        "mean_reuse_length": covered_steps / correct_reuses if correct_reuses else 0.0,
        "planner_decisions_saved": planner_decisions_saved,
        "compression_ratio": compressed_units / raw_steps if raw_steps else 1.0,
        "compression_gain": 1.0 - (compressed_units / raw_steps) if raw_steps else 0.0,
        "net_saved_steps": planner_decisions_saved - wrong_reuses,
    }


def dag_workflow_reuse_curve(
    model: DAGWorkflowModel,
    examples: list[Example],
    thresholds: list[float] | None = None,
    min_length: int = 2,
    max_length: int = 4,
) -> list[dict[str, float | int]]:
    if thresholds is None:
        thresholds = [round(value / 20, 2) for value in range(8, 20)]
    return [
        evaluate_dag_workflow_reuse(
            model,
            examples,
            min_length=min_length,
            max_length=max_length,
            min_step_probability=threshold,
        )
        for threshold in thresholds
    ]


def compress_with_subworkflows(
    candidates: list[SubworkflowCandidate],
    examples: list[Example],
) -> dict[str, float | int]:
    """Measure dictionary-style trace compression using discovered subflows."""

    by_task: dict[str, list[SubworkflowCandidate]] = defaultdict(list)
    for candidate in candidates:
        by_task[candidate.task_type].append(candidate)
    for task_type in by_task:
        by_task[task_type].sort(key=lambda row: (-row.length, -row.value_score, row.sequence))

    raw_steps = 0
    compressed_units = 0
    macro_uses = 0
    covered_steps = 0

    for rows in examples_by_trace(examples).values():
        actions = [row.action for row in rows]
        raw_steps += len(rows)
        index = 0
        while index < len(rows):
            task_type = rows[index].state.task_type
            match: SubworkflowCandidate | None = None
            for candidate in by_task.get(task_type, []):
                actual = tuple(actions[index : index + candidate.length])
                if actual == candidate.sequence:
                    match = candidate
                    break
            compressed_units += 1
            if match is None:
                index += 1
            else:
                macro_uses += 1
                covered_steps += match.length
                index += match.length

    return {
        "candidate_count": len(candidates),
        "raw_steps": raw_steps,
        "compressed_units": compressed_units,
        "macro_uses": macro_uses,
        "covered_steps": covered_steps,
        "covered_step_rate": covered_steps / raw_steps if raw_steps else 0.0,
        "mean_macro_length": covered_steps / macro_uses if macro_uses else 0.0,
        "planner_decisions_saved": max(0, raw_steps - compressed_units),
        "compression_ratio": compressed_units / raw_steps if raw_steps else 1.0,
        "compression_gain": 1.0 - (compressed_units / raw_steps) if raw_steps else 0.0,
    }
