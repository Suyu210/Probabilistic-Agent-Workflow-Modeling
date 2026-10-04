import math
from dataclasses import replace

import matplotlib.pyplot as plt
import pytest

from agent_flow_miner.dag_model import DAGWorkflowModel
from agent_flow_miner.models import MajorityActionModel, BigramActionModel, StateActionModel, SecondOrderStateModel
from agent_flow_miner.sample_data import generate_synthetic_events
from agent_flow_miner.state_abstraction import build_examples
from agent_flow_miner.unified_model import CascadeStateDagModel, StateConditionedWorkflowGraphModel
from agent_flow_miner.workflow_mining import evaluate_model_workflow_reuse
from agent_flow_miner import visualization


@pytest.mark.parametrize("model_class", [
    MajorityActionModel, BigramActionModel, StateActionModel, SecondOrderStateModel,
    DAGWorkflowModel, CascadeStateDagModel, StateConditionedWorkflowGraphModel,
])
def test_probabilities_normalize_and_refit_resets_counts(model_class):
    examples = build_examples(generate_synthetic_events(12, seed=3))
    labels = sorted({example.action for example in examples})
    model = model_class(labels=labels)
    model.fit(examples)
    previous = dict(model.global_counts)
    model.fit(examples)
    assert dict(model.global_counts) == previous
    unknown = replace(examples[0], state=replace(examples[0].state, task_type="unseen"))
    for example in [examples[0], examples[-1], unknown]:
        distribution = model.predict_proba(example)
        assert set(distribution) == set(labels)
        assert all(math.isfinite(p) and 0 <= p <= 1 for p in distribution.values())
        assert sum(distribution.values()) == pytest.approx(1)


def test_retrospective_windows_do_not_measure_top_action_accuracy():
    examples = build_examples(generate_synthetic_events(1, seed=13))
    labels = sorted({example.action for example in examples} | {"not_observed"})

    class WrongTopAction:
        def predict_proba(self, example):
            probabilities = {label: 0.0 for label in labels}
            probabilities[example.action] = 0.4
            probabilities["not_observed"] = 0.6
            return probabilities

    result = evaluate_model_workflow_reuse(WrongTopAction(), examples, min_step_probability=0.3)
    assert result["proposals"] > 0
    assert result["reuse_precision"] == 1
    assert result["wrong_reuses"] == 0


def test_plot_hides_undefined_precision_without_changing_data(tmp_path, monkeypatch):
    rows = [
        {"threshold": 0.4, "reuse_precision": 0.7, "proposals": 10,
         "correct_step_recall": 0.5, "compression_gain": 0.3, "raw_steps": 40},
        {"threshold": 0.9, "reuse_precision": 0.0, "proposals": 0,
         "correct_step_recall": 0.0, "compression_gain": 0.0, "raw_steps": 40},
    ]
    monkeypatch.setattr(visualization, "_finish", lambda path: None)
    try:
        visualization.plot_dag_reuse_compression(rows, tmp_path / "curve.png")
        assert math.isnan(plt.gca().lines[0].get_ydata()[1])
        assert rows[1]["reuse_precision"] == 0.0
    finally:
        plt.close("all")
