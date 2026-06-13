import csv
from pathlib import Path

from agent_flow_miner.experiment import run_experiment


def test_run_experiment_smoke(tmp_path: Path):
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "outputs"

    summary = run_experiment(data_dir=data_dir, output_dir=output_dir, n_traces=32, seed=5)
    with (output_dir / "tables" / "metrics.csv").open("r", encoding="utf-8", newline="") as handle:
        model_names = [row["model"] for row in csv.DictReader(handle)]

    assert summary["n_events"] > 0
    assert model_names[:4] == [
        "majority",
        "bigram_previous_tool",
        "state_markov",
        "second_order_state",
    ]
    assert model_names[4] == "dag_workflow_graph"
    assert (output_dir / "tables" / "metrics.csv").exists()
    assert (output_dir / "tables" / "dag_edges.csv").exists()
    assert (output_dir / "tables" / "dag_threshold_curve.csv").exists()
    assert (output_dir / "tables" / "dag_subworkflows.csv").exists()
    assert (output_dir / "tables" / "dag_workflow_reuse.csv").exists()
    assert (output_dir / "tables" / "dag_compression_summary.csv").exists()
    assert (output_dir / "tables" / "per_tool_recall.csv").exists()
    assert (output_dir / "figures" / "state_action_heatmap.png").stat().st_size > 1000
    assert (output_dir / "figures" / "dag_workflow_graph.png").stat().st_size > 1000
    assert (output_dir / "figures" / "dag_reuse_compression.png").stat().st_size > 1000
    assert (output_dir / "figures" / "dag_subworkflow_discovery.png").stat().st_size > 1000
    assert (output_dir / "increments" / "dag_model_report.md").exists()
    assert (output_dir / "increments" / "dag_workflow_reuse_e2e_report.md").exists()
    assert (output_dir / "report.md").read_text(encoding="utf-8").startswith("# AgentFlowMiner")
    assert int(summary["dag_compression_summary"]["raw_steps"]) > 0
