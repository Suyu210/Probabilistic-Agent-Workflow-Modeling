import pytest

from agent_flow_miner.load_data import event_from_mapping, event_to_mapping, read_events, write_csv, write_jsonl
from agent_flow_miner.sample_data import generate_synthetic_events
from agent_flow_miner.state_abstraction import build_examples
from agent_flow_miner.evaluation import split_by_trace


@pytest.mark.parametrize("key", ["step_index", "step", "t"])
def test_numeric_zero_step_is_valid(key):
    event = event_from_mapping({"trace_id": "test", key: 0, "tool_type": "inspect"})
    assert event.step_index == 0


def test_canonical_zero_step_takes_precedence():
    event = event_from_mapping({"trace_id": "test", "step_index": 0, "step": 9, "tool_type": "inspect"})
    assert event.step_index == 0


@pytest.mark.parametrize("extension", ["jsonl", "csv"])
def test_generated_events_round_trip(tmp_path, extension):
    events = generate_synthetic_events(n_traces=8, seed=13)
    rows = [event_to_mapping(event) for event in events]
    path = tmp_path / f"traces.{extension}"
    if extension == "jsonl":
        write_jsonl(path, rows)
    else:
        import json

        rows = [{**row, "metadata": json.dumps(row["metadata"])} for row in rows]
        write_csv(path, rows, list(rows[0]))
    assert read_events(path) == events


def test_missing_step_is_rejected():
    with pytest.raises(ValueError, match="missing step"):
        event_from_mapping({"trace_id": "test", "tool_type": "inspect"})


def test_invalid_jsonl_reports_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("{bad\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r":1"):
        read_events(path)


def test_unsupported_input_format(tmp_path):
    with pytest.raises(ValueError, match="unsupported"):
        read_events(tmp_path / "traces.txt")


def test_split_is_trace_disjoint():
    examples = build_examples(generate_synthetic_events(20, seed=7))
    train, test = split_by_trace(examples)
    assert len({x.trace_id for x in train}) == 14
    assert len({x.trace_id for x in test}) == 6
    assert not ({x.trace_id for x in train} & {x.trace_id for x in test})
