from __future__ import annotations

from collections import defaultdict

from .schema import Event, Example, State


SUCCESS_STATUSES = {"ok", "success", "completed", "pass", "passed"}


def budget_bucket(value: float) -> str:
    if value >= 0.66:
        return "budget_high"
    if value >= 0.33:
        return "budget_medium"
    if value > 0.0:
        return "budget_low"
    return "budget_depleted"


def status_is_success(status: str) -> bool:
    return str(status).strip().lower() in SUCCESS_STATUSES


def abstract_state(current: Event, previous: Event | None) -> State:
    previous_tool = previous.tool_type if previous else "START"
    previous_error = previous is not None and not status_is_success(previous.status)
    return State(
        task_type=current.task_type,
        current_phase=current.phase,
        previous_tool_type=previous_tool,
        error_flag="prev_error" if previous_error else "prev_ok",
        evidence_flag="evidence_yes" if current.evidence_obtained else "evidence_no",
        budget_bucket=budget_bucket(current.budget_remaining),
    )


def build_examples(events: list[Event]) -> list[Example]:
    """Convert ordered events into next-action prediction examples."""

    by_trace: dict[str, list[Event]] = defaultdict(list)
    for event in events:
        by_trace[event.trace_id].append(event)

    examples: list[Example] = []
    for trace_id in sorted(by_trace):
        ordered = sorted(by_trace[trace_id], key=lambda item: item.step_index)
        previous_event: Event | None = None
        previous_state: State | None = None
        history: list[str] = []
        for event in ordered:
            state = abstract_state(event, previous_event)
            examples.append(
                Example(
                    trace_id=event.trace_id,
                    step_index=event.step_index,
                    state=state,
                    previous_state=previous_state,
                    action=event.tool_type,
                    success=status_is_success(event.status),
                    cost_tokens=event.cost_tokens,
                    latency_ms=event.latency_ms,
                    history=tuple(history),
                )
            )
            previous_event = event
            previous_state = state
            history.append(event.tool_type)
    return examples
