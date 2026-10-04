from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from dataclasses import replace

from .dag_model import DAGWorkflowModel
from .models import ProbabilisticModel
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


def _window_model_probabilities(
    model: ProbabilisticModel,
    window: list[Example],
) -> tuple[float, ...]:
    """Probability assigned by a model to the observed action at each window step."""

    probabilities: list[float] = []
    for example in window:
        distribution = model.predict_proba(example)
        probabilities.append(distribution.get(example.action, 0.0))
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


def recommend_model_workflow(
    model: ProbabilisticModel,
    example: Example,
    max_length: int = 4,
    min_step_probability: float = 0.65,
) -> WorkflowRecommendation:
    """Propose a macro by updating history only, not the environment state.

    Valid as a prefix-model proposal; state-aware models need a transition
    model or observed future states before this can represent execution.
    """

    future_history = list(example.history)
    actions: list[str] = []
    probabilities: list[float] = []
    matched_depth = -1
    if hasattr(model, "matched_depth"):
        matched_depth = int(model.matched_depth(example))  # type: ignore[attr-defined]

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


def recommend_dag_workflow(
    model: DAGWorkflowModel,
    example: Example,
    max_length: int = 4,
    min_step_probability: float = 0.65,
) -> WorkflowRecommendation:
    """Roll the DAG forward greedily into a reusable macro candidate."""

    return recommend_model_workflow(
        model,
        example,
        max_length=max_length,
        min_step_probability=min_step_probability,
    )


def evaluate_model_workflow_reuse(
    model: ProbabilisticModel,
    examples: list[Example],
    min_length: int = 2,
    max_length: int = 4,
    min_step_probability: float = 0.65,
) -> dict[str, float | int]:
    """Evaluate model-supported stable-window reuse with non-overlapping placement.

    Unlike the DAG-only forward proposal, this retrospective diagnostic scores
    models without inventing future states. A window is reusable when the model
    assigns at least the threshold probability to every observed action in that
    contiguous workflow fragment. It reads future states and actions. Accepted
    windows are correct by construction; precision is not online reliability.
    """

    raw_steps = 0
    compressed_units = 0
    proposals = 0
    correct_reuses = 0
    wrong_reuses = 0
    covered_steps = 0
    proposed_steps = 0

    for rows in examples_by_trace(examples).values():
        raw_steps += len(rows)
        index = 0
        while index < len(rows):
            reusable_length = 0
            for length in range(min(max_length, len(rows) - index), min_length - 1, -1):
                window = rows[index : index + length]
                probabilities = _window_model_probabilities(model, window)
                if probabilities and min(probabilities) >= min_step_probability:
                    reusable_length = length
                    break

            if reusable_length < min_length:
                compressed_units += 1
                index += 1
                continue

            proposals += 1
            correct_reuses += 1
            proposed_steps += reusable_length
            covered_steps += reusable_length
            compressed_units += 1
            index += reusable_length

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


def evaluate_dag_workflow_reuse(
    model: DAGWorkflowModel,
    examples: list[Example],
    min_length: int = 2,
    max_length: int = 4,
    min_step_probability: float = 0.65,
) -> dict[str, float | int]:
    """Replay forward DAG proposals against logged suffixes, without execution."""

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


def model_workflow_reuse_curve(
    model: ProbabilisticModel,
    examples: list[Example],
    thresholds: list[float] | None = None,
    min_length: int = 2,
    max_length: int = 4,
) -> list[dict[str, float | int]]:
    if thresholds is None:
        thresholds = [round(value / 20, 2) for value in range(8, 20)]
    return [
        evaluate_model_workflow_reuse(
            model,
            examples,
            min_length=min_length,
            max_length=max_length,
            min_step_probability=threshold,
        )
        for threshold in thresholds
    ]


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


def mine_probabilistic_subworkflows(
    model: ProbabilisticModel,
    examples: list[Example],
    min_length: int = 2,
    max_length: int = 4,
    min_occurrences: int = 3,
    min_step_probability: float = 0.50,
    top_n: int = 50,
) -> list[SubworkflowCandidate]:
    """Discover repeated action windows that a probabilistic model considers stable."""

    windows: dict[tuple[str, tuple[str, ...]], list[list[Example]]] = defaultdict(list)
    for rows in examples_by_trace(examples).values():
        actions = [row.action for row in rows]
        for index in range(len(rows)):
            task_type = rows[index].state.task_type
            for length in range(min_length, max_length + 1):
                if index + length > len(rows):
                    break
                sequence = tuple(actions[index : index + length])
                windows[(task_type, sequence)].append(rows[index : index + length])

    candidates: list[SubworkflowCandidate] = []
    for (task_type, sequence), occurrences in windows.items():
        if len(occurrences) < min_occurrences:
            continue
        trace_support = len({window[0].trace_id for window in occurrences})
        step_probability_sets = [_window_model_probabilities(model, window) for window in occurrences]
        stable_sets = [probs for probs in step_probability_sets if probs and min(probs) >= min_step_probability]
        if not stable_sets:
            continue
        all_step_probabilities = [prob for probs in stable_sets for prob in probs]
        min_probability = min(all_step_probabilities)
        mean_path_probability = sum(math.prod(probs) for probs in stable_sets) / len(stable_sets)
        total_tokens = sum(sum(row.cost_tokens for row in window) for window in occurrences)
        successful_occurrences = sum(1 for window in occurrences if all(row.success for row in window))
        success_rate = successful_occurrences / len(occurrences)
        saved_steps_per_use = max(0, len(sequence) - 1)
        stability_rate = len(stable_sets) / len(occurrences)
        value_score = (
            trace_support
            * saved_steps_per_use
            * min_probability
            * max(success_rate, 0.01)
            * stability_rate
        )

        candidates.append(
            SubworkflowCandidate(
                task_type=task_type,
                sequence=sequence,
                length=len(sequence),
                occurrence_count=len(occurrences),
                trace_support=trace_support,
                path_probability=mean_path_probability,
                min_step_probability=min_probability,
                success_rate=success_rate,
                mean_tokens_per_occurrence=total_tokens / len(occurrences),
                saved_steps_per_use=saved_steps_per_use,
                value_score=value_score,
            )
        )

    candidates.sort(
        key=lambda row: (
            -row.value_score,
            -row.trace_support,
            -row.occurrence_count,
            -row.length,
            row.task_type,
            row.sequence,
        )
    )
    return candidates[:top_n]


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
