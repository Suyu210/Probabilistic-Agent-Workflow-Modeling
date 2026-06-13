from agent_flow_miner.evaluation import evaluate_model, per_class_recall, threshold_curve
from agent_flow_miner.models import MajorityActionModel
from agent_flow_miner.schema import Example, Prediction, State


def _example(action: str) -> Example:
    state = State("research", "retrieval", "planner", "prev_ok", "evidence_no", "budget_high")
    return Example("t", 0, state, action, True, 1, 1)


def test_evaluate_model_reports_accuracy_and_macro_recall():
    labels = ["search", "browse"]
    train = [_example("search"), _example("search"), _example("browse")]
    test = [_example("search"), _example("browse")]
    model = MajorityActionModel(labels=labels, alpha=0.0)
    model.fit(train)

    metrics, predictions = evaluate_model("majority", model, test, labels)

    assert metrics["accuracy"] == 0.5
    assert metrics["macro_recall"] == 0.5
    assert per_class_recall(predictions, labels) == {"browse": 0.0, "search": 1.0}


def test_threshold_curve_conservative_recall_drops_when_threshold_blocks_predictions():
    predictions = [
        Prediction("search", "search", 0.9, {"search": 0.9, "browse": 0.1}, "t1", 0),
        Prediction("browse", "browse", 0.4, {"search": 0.6, "browse": 0.4}, "t2", 0),
    ]

    rows = threshold_curve(predictions, ["search", "browse"], thresholds=[0.0, 0.5])

    assert rows[0]["reuse_coverage"] == 1.0
    assert rows[0]["correct_reuse_recall"] == 1.0
    assert rows[1]["reuse_coverage"] == 0.5
    assert rows[1]["correct_reuse_recall"] == 0.5

