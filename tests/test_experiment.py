from pathlib import Path

from agent_flow_miner.experiment import run_experiment


def test_run_experiment_smoke(tmp_path: Path):
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "outputs"

    summary = run_experiment(data_dir=data_dir, output_dir=output_dir, n_traces=32, seed=5)

    assert summary["n_events"] > 0
    assert (output_dir / "tables" / "metrics.csv").exists()
    assert (output_dir / "tables" / "per_tool_recall.csv").exists()
    assert (output_dir / "figures" / "state_action_heatmap.png").stat().st_size > 1000
    assert (output_dir / "report.md").read_text(encoding="utf-8").startswith("# AgentFlowMiner")

