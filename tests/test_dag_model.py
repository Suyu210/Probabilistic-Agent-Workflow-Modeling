from agent_flow_miner.dag_model import DAGWorkflowModel
from agent_flow_miner.schema import Example, State


def _state(task_type: str = "research") -> State:
    return State(task_type, "retrieval", "planner", "prev_ok", "evidence_no", "budget_high")


def _example(history: tuple[str, ...], action: str, task_type: str = "research") -> Example:
    return Example(
        trace_id="t",
        step_index=len(history),
        state=_state(task_type),
        action=action,
        success=True,
        cost_tokens=1,
        latency_ms=1,
        history=history,
    )


def test_dag_model_uses_longest_matching_history_suffix():
    labels = ["search", "browse", "verify"]
    train = [
        _example(("planner",), "search"),
        _example(("planner",), "search"),
        _example(("planner",), "browse"),
        _example(("planner", "search"), "verify"),
        _example(("planner", "search"), "verify"),
    ]
    model = DAGWorkflowModel(labels=labels, alpha=0.0, max_depth=3)

    model.fit(train)
    probabilities = model.predict_proba(_example(("x", "planner", "search"), "verify"))

    assert probabilities["verify"] == 1.0
    assert model.matched_depth(_example(("x", "planner", "search"), "verify")) == 2


def test_dag_edges_are_prefix_expansions():
    model = DAGWorkflowModel(labels=["search"], alpha=0.0, max_depth=2)
    model.fit([_example((), "search"), _example((), "search")])

    edges = model.dag_edges(min_count=1)

    assert len(edges) == 1
    assert edges[0].source == ()
    assert edges[0].target == ("search",)
    assert edges[0].probability == 1.0
