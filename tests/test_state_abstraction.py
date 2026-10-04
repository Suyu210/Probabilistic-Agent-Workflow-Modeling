from agent_flow_miner.schema import Event
from agent_flow_miner.state_abstraction import abstract_state, budget_bucket, build_examples


def test_budget_bucket_boundaries():
    assert budget_bucket(0.90) == "budget_high"
    assert budget_bucket(0.50) == "budget_medium"
    assert budget_bucket(0.10) == "budget_low"
    assert budget_bucket(0.00) == "budget_depleted"


def test_abstract_state_uses_previous_error_and_tool():
    previous = Event(
        trace_id="t1",
        step_index=0,
        task_type="coding",
        phase="verification",
        tool_name="run_tests",
        tool_type="run_tests",
        status="error",
    )
    current = Event(
        trace_id="t1",
        step_index=1,
        task_type="coding",
        phase="recovery",
        tool_name="planner",
        tool_type="planner",
        evidence_obtained=True,
        budget_remaining=0.25,
    )

    state = abstract_state(current, previous)

    assert state.previous_tool_type == "run_tests"
    assert state.error_flag == "prev_error"
    assert state.evidence_flag == "evidence_yes"
    assert state.budget_bucket == "budget_low"


def test_build_examples_preserves_previous_state():
    events = [
        Event("t1", 0, "research", "planning", "planner", "planner"),
        Event("t1", 1, "research", "retrieval", "search", "search"),
    ]

    examples = build_examples(events)

    assert len(examples) == 2
    assert examples[0].previous_state is None
    assert examples[1].previous_state == examples[0].state
    assert examples[1].state.previous_tool_type == "planner"
    assert examples[0].history == ()
    assert examples[1].history == ("planner",)
