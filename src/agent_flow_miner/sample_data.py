from __future__ import annotations

import random
from dataclasses import asdict

from .load_data import write_jsonl
from .schema import Event


TEMPLATES = {
    "research": [
        ("planning", "planner"),
        ("retrieval", "search"),
        ("retrieval", "browse"),
        ("extraction", "extract"),
        ("verification", "verify"),
        ("synthesis", "synthesize"),
        ("finalization", "final"),
    ],
    "coding": [
        ("planning", "planner"),
        ("inspection", "inspect_code"),
        ("editing", "edit_code"),
        ("verification", "run_tests"),
        ("editing", "edit_code"),
        ("verification", "run_tests"),
        ("finalization", "final"),
    ],
    "data_analysis": [
        ("planning", "planner"),
        ("retrieval", "load_data"),
        ("preparation", "clean_data"),
        ("modeling", "fit_model"),
        ("evaluation", "evaluate_model"),
        ("visualization", "plot_results"),
        ("finalization", "final"),
    ],
    "customer_service": [
        ("planning", "planner"),
        ("retrieval", "lookup_account"),
        ("retrieval", "search_catalog"),
        ("execution", "update_record"),
        ("communication", "send_message"),
        ("verification", "verify"),
        ("finalization", "final"),
    ],
}

EVIDENCE_TOOLS = {"browse", "extract", "verify", "load_data", "evaluate_model", "lookup_account"}
COSTS = {
    "planner": (1400, 1500),
    "search": (320, 800),
    "browse": (420, 1200),
    "extract": (520, 900),
    "verify": (450, 900),
    "synthesize": (1100, 1300),
    "inspect_code": (520, 700),
    "edit_code": (900, 1100),
    "run_tests": (350, 1800),
    "load_data": (280, 700),
    "clean_data": (650, 1000),
    "fit_model": (850, 1800),
    "evaluate_model": (520, 900),
    "plot_results": (760, 1000),
    "lookup_account": (250, 500),
    "search_catalog": (420, 850),
    "update_record": (600, 700),
    "send_message": (550, 600),
    "final": (700, 500),
}


def _maybe_alter_sequence(sequence: list[tuple[str, str]], rng: random.Random) -> list[tuple[str, str]]:
    altered = list(sequence)
    if rng.random() < 0.18 and ("verification", "run_tests") in altered:
        index = altered.index(("verification", "run_tests"))
        altered.insert(index + 1, ("debugging", "inspect_code"))
        altered.insert(index + 2, ("editing", "edit_code"))
    if rng.random() < 0.14 and ("retrieval", "browse") in altered:
        index = altered.index(("retrieval", "browse"))
        altered.insert(index + 1, ("retrieval", "search"))
    if rng.random() < 0.12 and ("visualization", "plot_results") in altered:
        altered.insert(-1, ("evaluation", "evaluate_model"))
    return altered


def generate_synthetic_events(n_traces: int = 240, seed: int = 13) -> list[Event]:
    """Generate a deterministic demonstration corpus.

    The sample is deliberately structured, not meant to replace a public
    benchmark. It gives the project a reproducible closed loop before AppWorld,
    BFCL, or ToolBench traces are imported.
    """

    rng = random.Random(seed)
    task_types = list(TEMPLATES)
    events: list[Event] = []

    for trace_index in range(n_traces):
        task_type = task_types[trace_index % len(task_types)]
        sequence = _maybe_alter_sequence(TEMPLATES[task_type], rng)
        evidence = False
        previous_failed = False
        trace_id = f"trace_{trace_index:04d}_{task_type}"

        for step_index, (phase, tool_type) in enumerate(sequence):
            current_tool = tool_type
            current_phase = phase
            if previous_failed and rng.random() < 0.72:
                current_phase = "recovery"
                current_tool = "planner" if rng.random() < 0.55 else sequence[max(step_index - 1, 0)][1]

            base_error_rate = 0.04
            if current_tool in {"run_tests", "fit_model", "update_record"}:
                base_error_rate = 0.12
            if previous_failed:
                base_error_rate = 0.07
            status = "error" if rng.random() < base_error_rate else "ok"

            token_base, latency_base = COSTS[current_tool]
            event = Event(
                trace_id=trace_id,
                step_index=step_index,
                task_type=task_type,
                phase=current_phase,
                tool_name=current_tool,
                tool_type=current_tool,
                status=status,
                evidence_obtained=evidence,
                budget_remaining=max(0.05, 1.0 - step_index / max(1, len(sequence) - 1)),
                cost_tokens=max(50, int(rng.gauss(token_base, token_base * 0.12))),
                latency_ms=max(50, int(rng.gauss(latency_base, latency_base * 0.20))),
                metadata={"synthetic": True},
            )
            events.append(event)
            if status == "ok" and current_tool in EVIDENCE_TOOLS:
                evidence = True
            previous_failed = status != "ok"

    return events


def write_synthetic_jsonl(path: str, n_traces: int = 240, seed: int = 13) -> list[Event]:
    events = generate_synthetic_events(n_traces=n_traces, seed=seed)
    write_jsonl(path, (asdict(event) for event in events))
    return events

