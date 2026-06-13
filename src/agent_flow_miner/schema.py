from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Event:
    """One observed tool/API/action event in an agent trajectory."""

    trace_id: str
    step_index: int
    task_type: str
    phase: str
    tool_name: str
    tool_type: str
    status: str = "ok"
    evidence_obtained: bool = False
    budget_remaining: float = 1.0
    cost_tokens: int = 0
    latency_ms: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class State:
    """Interpretable discrete state used by the first-stage Markov model."""

    task_type: str
    current_phase: str
    previous_tool_type: str
    error_flag: str
    evidence_flag: str
    budget_bucket: str

    def key(self) -> tuple[str, str, str, str, str, str]:
        return (
            self.task_type,
            self.current_phase,
            self.previous_tool_type,
            self.error_flag,
            self.evidence_flag,
            self.budget_bucket,
        )

    def label(self) -> str:
        parts = [
            self.task_type,
            self.current_phase,
            f"prev={self.previous_tool_type}",
            self.error_flag,
            self.evidence_flag,
            self.budget_bucket,
        ]
        return "|".join(parts)


@dataclass(frozen=True)
class Example:
    """A supervised next-action prediction example."""

    trace_id: str
    step_index: int
    state: State
    action: str
    success: bool
    cost_tokens: int
    latency_ms: int
    previous_state: State | None = None
    history: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Prediction:
    truth: str
    predicted: str
    confidence: float
    probabilities: dict[str, float]
    trace_id: str
    step_index: int
