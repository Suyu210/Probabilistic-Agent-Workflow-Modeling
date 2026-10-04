from agent_flow_miner.evaluation import conditional_information_rows
from agent_flow_miner.schema import Example, State
from agent_flow_miner.unified_model import CascadeStateDagModel, StateConditionedWorkflowGraphModel
from agent_flow_miner.workflow_mining import mine_probabilistic_subworkflows, model_workflow_reuse_curve


def _state(phase: str) -> State:
    return State("coding", phase, "run_tests", "prev_ok", "evidence_yes", "budget_medium")


def _example(trace_id: str, step_index: int, phase: str, history: tuple[str, ...], action: str) -> Example:
    return Example(
        trace_id=trace_id,
        step_index=step_index,
        state=_state(phase),
        action=action,
        success=True,
        cost_tokens=1,
        latency_ms=1,
        history=history,
    )


def _joint_examples() -> list[Example]:
    examples: list[Example] = []
    for index in range(4):
        examples.append(
            _example(
                trace_id=f"recover-{index}",
                step_index=2,
                phase="debugging",
                history=("edit_code", "run_tests"),
                action="inspect_code",
            )
        )
        examples.append(
            _example(
                trace_id=f"final-{index}",
                step_index=2,
                phase="finalizing",
                history=("edit_code", "run_tests"),
                action="final_answer",
            )
        )
    return examples


def test_unified_model_conditions_same_prefix_on_state():
    labels = ["final_answer", "inspect_code"]
    train = _joint_examples()
    model = StateConditionedWorkflowGraphModel(labels=labels, alpha=0.0, max_depth=3, min_joint_support=1)

    model.fit(train)
    debugging = _example("probe-1", 2, "debugging", ("edit_code", "run_tests"), "inspect_code")
    finalizing = _example("probe-2", 2, "finalizing", ("edit_code", "run_tests"), "final_answer")

    debugging_probabilities = model.predict_proba(debugging)
    finalizing_probabilities = model.predict_proba(finalizing)

    assert debugging_probabilities["inspect_code"] > debugging_probabilities["final_answer"]
    assert finalizing_probabilities["final_answer"] > finalizing_probabilities["inspect_code"]
    assert model.matched_depth(debugging) == 2
    assert model.joint_support(debugging) == 4


def test_joint_information_reduces_prefix_uncertainty():
    rows = conditional_information_rows(_joint_examples(), max_depth=3)
    row = rows[0]

    assert row["h_action_given_state_prefix"] <= row["h_action_given_prefix"]
    assert row["i_action_state_given_prefix"] > 0


def test_generic_workflow_reuse_runs_for_cascade_and_unified_models():
    labels = ["final_answer", "inspect_code"]
    train = _joint_examples()
    cascade = CascadeStateDagModel(labels=labels, alpha=0.0, max_depth=3)
    unified = StateConditionedWorkflowGraphModel(labels=labels, alpha=0.0, max_depth=3, min_joint_support=1)
    cascade.fit(train)
    unified.fit(train)

    cascade_rows = model_workflow_reuse_curve(cascade, train, thresholds=[0.5], min_length=1, max_length=2)
    unified_rows = model_workflow_reuse_curve(unified, train, thresholds=[0.5], min_length=1, max_length=2)
    candidates = mine_probabilistic_subworkflows(unified, train, min_length=1, max_length=1, min_occurrences=2)

    assert cascade_rows[0]["proposals"] > 0
    assert unified_rows[0]["proposals"] > 0
    assert candidates
