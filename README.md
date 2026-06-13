# AgentFlowMiner

AgentFlowMiner is a small research-to-code project for **state-transition probability modeling of tool-using AI agent trajectories**.

The first-stage question is deliberately narrow:

> Can historical agent tool-call trajectories be abstracted into interpretable states that predict the next tool/action with useful accuracy and recall, and can high-confidence states support reusable workflow decisions that reduce replanning cost?

## What This Project Builds

- A trajectory schema for JSONL/CSV agent event logs.
- A first-version state abstraction:
  `(task_type, current_phase, previous_tool_type, error_flag, evidence_flag, budget_bucket)`.
- Baselines:
  `majority`, `bigram_previous_tool`, `state_markov`, `second_order_state`.
- A DAG workflow graph model:
  `dag_workflow_graph`.
- Core metrics:
  `accuracy`, `macro_recall`, per-tool recall, top-k accuracy, NLL, Brier score, calibration bins.
- Confidence-gated reuse analysis:
  coverage, gated accuracy, recall retained, false reuse rate, planner calls saved, estimated token savings.
- DAG workflow-mining outputs:
  reusable subworkflow candidates, online reuse precision/recall, and process compression gain.
- Visual outputs:
  heatmap, transition network, confidence-accuracy curve, cost-recall curve, per-tool recall chart, DAG graph, workflow reuse/compression chart, and subworkflow discovery chart.

## Quick Start

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
python -m agent_flow_miner.cli run
```

The default run uses a deterministic synthetic sample so the project has a reproducible closed loop before public benchmark traces are imported.

## Outputs

After `python -m agent_flow_miner.cli run`, the main artifacts are:

- `data/raw/sample_agent_traces.jsonl`
- `data/processed/examples.csv`
- `outputs/report.md`
- `outputs/tables/metrics.csv`
- `outputs/tables/per_tool_recall.csv`
- `outputs/tables/threshold_curve.csv`
- `outputs/tables/dag_subworkflows.csv`
- `outputs/tables/dag_workflow_reuse.csv`
- `outputs/tables/dag_compression_summary.csv`
- `outputs/figures/state_action_heatmap.png`
- `outputs/figures/transition_network.png`
- `outputs/figures/confidence_accuracy.png`
- `outputs/figures/cost_savings.png`
- `outputs/figures/per_tool_recall.png`
- `outputs/figures/dag_workflow_graph.png`
- `outputs/figures/dag_reuse_compression.png`
- `outputs/figures/dag_subworkflow_discovery.png`

## Use Real Trajectories

Prepare a JSONL or CSV file with these columns:

| Field | Required | Meaning |
|---|---:|---|
| `trace_id` | yes | Trajectory/case identifier |
| `step_index` | yes | Step order within trajectory |
| `task_type` | yes | Task family, such as research/coding/customer_service |
| `phase` | yes | Current workflow phase |
| `tool_name` | yes | Concrete tool/API name |
| `tool_type` | yes | Normalized action label to predict |
| `status` | no | `ok`/`error`; default `ok` |
| `evidence_obtained` | no | Whether key evidence exists before this action |
| `budget_remaining` | no | Float in `[0, 1]`; default `1.0` |
| `cost_tokens` | no | Token cost estimate |
| `latency_ms` | no | Latency estimate |

Then run:

```powershell
python -m agent_flow_miner.cli run --raw-path data/raw/your_traces.jsonl
```

## Project Documents

- `docs/research_design.md`: research question, FINER assessment, method design.
- `docs/mathematical_mapping.md`: domain-to-math abstraction and metric definitions.
- `docs/requirements_spec.md`: requirements, acceptance criteria, data contract.
- `docs/requirements_unified_probabilistic_workflow_graph.md`: new requirement analysis for the unified state-conditioned probabilistic workflow graph.
- `docs/architecture.md`: module structure and data flow.
- `docs/research_iteration_process_record.md`: independent record of the research-thinking iteration from need to model, validation, problem discovery, and re-abstraction.
- `docs/increments/2026-06-13-dag-graph-model-design.md`: incremental DAG graph model design.
- `docs/increments/2026-06-13-dag-graph-e2e-results.md`: incremental E2E DAG comparison results.
- `docs/increments/2026-06-13-dag-workflow-reuse-compression-subflow-e2e.md`: incremental DAG workflow reuse, process compression, and subworkflow discovery requirement.
- `references/literature_notes.md`: background literature and source quality notes.

## Scope Boundary

The project does **not** build a production agent orchestrator or prompt/memory framework. It now includes an offline DAG workflow-mining layer that discovers reusable subworkflows, measures process compression, and evaluates DAG macro reuse on held-out traces.
