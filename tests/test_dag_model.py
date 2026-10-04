from agent_flow_miner.dag_model import DAGWorkflowModel
from agent_flow_miner.schema import Example, State
from agent_flow_miner.workflow_mining import (
    compress_with_subworkflows,
    evaluate_dag_workflow_reuse,
    mine_reusable_subworkflows,
)


def _state(task_type: str = "research") -> State:
    return State(task_type, "retrieval", "planner", "prev_ok", "evidence_no", "budget_high")


def _example(history: tuple[str, ...], action: str, task_type: str = "research", trace_id: str = "t") -> Example:
    return Example(
        trace_id=trace_id,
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


def test_dag_mines_reusable_subworkflows():
    labels = ["planner", "search", "browse", "verify"]
    train = []
    for index in range(4):
        trace_id = f"t{index}"
        train.extend(
            [
                _example((), "planner", trace_id=trace_id),
                _example(("planner",), "search", trace_id=trace_id),
                _example(("planner", "search"), "browse", trace_id=trace_id),
                _example(("planner", "search", "browse"), "verify", trace_id=trace_id),
            ]
        )
    model = DAGWorkflowModel(labels=labels, alpha=0.0, max_depth=4)

    model.fit(train)
    candidates = mine_reusable_subworkflows(
        model,
        train,
        min_length=2,
        min_occurrences=2,
        min_step_probability=0.8,
    )

    sequences = {candidate.sequence for candidate in candidates}
    assert ("planner", "search") in sequences
    assert any(candidate.saved_steps_per_use > 0 for candidate in candidates)


def test_dag_workflow_reuse_and_compression_metrics():
    labels = ["planner", "search", "browse", "verify"]
    train = []
    for index in range(4):
        trace_id = f"t{index}"
        train.extend(
            [
                _example((), "planner", trace_id=trace_id),
                _example(("planner",), "search", trace_id=trace_id),
                _example(("planner", "search"), "browse", trace_id=trace_id),
                _example(("planner", "search", "browse"), "verify", trace_id=trace_id),
            ]
        )
    model = DAGWorkflowModel(labels=labels, alpha=0.0, max_depth=4)
    model.fit(train)
    candidates = mine_reusable_subworkflows(
        model,
        train,
        min_length=2,
        min_occurrences=2,
        min_step_probability=0.8,
    )

    reuse = evaluate_dag_workflow_reuse(
        model,
        train,
        min_length=2,
        max_length=4,
        min_step_probability=0.8,
    )
    compression = compress_with_subworkflows(candidates, train)

    assert reuse["correct_reuses"] > 0
    assert reuse["reuse_precision"] == 1.0
    assert reuse["compression_gain"] > 0.0
    assert compression["macro_uses"] > 0
    assert compression["compression_gain"] > 0.0
