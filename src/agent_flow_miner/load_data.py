from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

from .schema import Event


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y", "ok", "success"}


def _as_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def event_from_mapping(row: dict[str, Any]) -> Event:
    """Normalize a JSON/CSV row into the internal event schema."""

    trace_id = row.get("trace_id") or row.get("case_id") or row.get("trajectory_id")
    step_index = next(
        (row[key] for key in ("step_index", "step", "t") if row.get(key) not in (None, "")),
        None,
    )
    if trace_id is None:
        raise ValueError(f"missing trace_id/case_id/trajectory_id in row: {row}")
    if step_index is None:
        raise ValueError(f"missing step_index/step/t in row: {row}")

    tool_type = row.get("tool_type") or row.get("action_type") or row.get("action")
    tool_name = row.get("tool_name") or row.get("api_name") or tool_type
    if not tool_type:
        raise ValueError(f"missing tool_type/action in row: {row}")

    metadata = row.get("metadata") or {}
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError:
            metadata = {"raw_metadata": metadata}

    return Event(
        trace_id=str(trace_id),
        step_index=int(step_index),
        task_type=str(row.get("task_type") or "unknown_task"),
        phase=str(row.get("phase") or row.get("current_phase") or "unknown_phase"),
        tool_name=str(tool_name),
        tool_type=str(tool_type),
        status=str(row.get("status") or "ok"),
        evidence_obtained=_as_bool(row.get("evidence_obtained") or row.get("evidence_flag")),
        budget_remaining=_as_float(row.get("budget_remaining"), default=1.0),
        cost_tokens=_as_int(row.get("cost_tokens"), default=0),
        latency_ms=_as_int(row.get("latency_ms"), default=0),
        metadata=metadata,
    )


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def read_csv(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: str | Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_events(path: str | Path) -> list[Event]:
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        rows = read_jsonl(path)
    elif path.suffix.lower() == ".csv":
        rows = read_csv(path)
    else:
        raise ValueError(f"unsupported trajectory file type: {path.suffix}")
    return [event_from_mapping(row) for row in rows]


def event_to_mapping(event: Event) -> dict[str, Any]:
    return {
        "trace_id": event.trace_id,
        "step_index": event.step_index,
        "task_type": event.task_type,
        "phase": event.phase,
        "tool_name": event.tool_name,
        "tool_type": event.tool_type,
        "status": event.status,
        "evidence_obtained": event.evidence_obtained,
        "budget_remaining": event.budget_remaining,
        "cost_tokens": event.cost_tokens,
        "latency_ms": event.latency_ms,
        "metadata": event.metadata,
    }
