from agent_flow_miner.models import MajorityActionModel, StateActionModel
from agent_flow_miner.schema import Example, State


def _example(state: State, action: str) -> Example:
    return Example(
        trace_id="t",
        step_index=0,
        state=state,
        action=action,
        success=True,
        cost_tokens=1,
        latency_ms=1,
    )


def test_state_action_model_learns_state_specific_distribution():
    state = State("research", "retrieval", "planner", "prev_ok", "evidence_no", "budget_high")
    other_state = State("coding", "editing", "inspect", "prev_ok", "evidence_no", "budget_medium")
    labels = ["search", "browse", "edit_code"]
    examples = [
        _example(state, "search"),
        _example(state, "search"),
        _example(state, "browse"),
        _example(other_state, "edit_code"),
    ]

    model = StateActionModel(labels=labels, alpha=0.0)
    model.fit(examples)
    probabilities = model.predict_proba(_example(state, "search"))

    assert probabilities["search"] == 2 / 3
    assert probabilities["browse"] == 1 / 3
    assert probabilities["edit_code"] == 0


def test_majority_model_uses_global_counts_with_smoothing():
    state = State("research", "retrieval", "planner", "prev_ok", "evidence_no", "budget_high")
    examples = [_example(state, "search"), _example(state, "search"), _example(state, "browse")]
    model = MajorityActionModel(labels=["search", "browse"], alpha=1.0)

    model.fit(examples)
    probabilities = model.predict_proba(_example(state, "search"))

    assert probabilities["search"] > probabilities["browse"]
    assert abs(sum(probabilities.values()) - 1.0) < 1e-9

