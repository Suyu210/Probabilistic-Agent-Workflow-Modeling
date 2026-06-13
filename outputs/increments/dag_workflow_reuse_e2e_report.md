# Incremental E2E Report: DAG Workflow Reuse, Compression, and Subworkflow Discovery

## New Requirement

Use the DAG workflow graph model not only for next-action prediction, but also to implement three workflow-level abilities:

1. Workflow reuse: propose a multi-step macro when DAG transition probabilities are stable.
2. Process compression: replace repeated tool-call fragments with discovered macro units.
3. Subworkflow discovery: list high-support, high-stability DAG paths as reusable workflow candidates.

All existing baseline models remain unchanged. This increment adds a workflow-mining layer above `dag_workflow_graph`.

## Mathematical Object

For a trace prefix `p_t = (a_0, ..., a_{t-1})`, the DAG estimates:

```text
P(a_t | task_type, suffix_k(p_t))
```

A reusable subworkflow is a path:

```text
pi = (a_i, a_{i+1}, ..., a_j)
```

with enough occurrence support, high step probability, high path probability, and high success rate. Compression value is measured by replacing `|pi|` individual decisions with one macro unit, saving `|pi| - 1` planner decisions per successful reuse.

## E2E Workflow-Reuse Result

| Threshold | Proposals | Correct Reuses | Reuse Precision | Correct Step Recall | Compression Gain | Net Saved Steps |
|---:|---:|---:|---:|---:|---:|---:|
| 0.40 | 175 | 108 | 0.617 | 0.634 | 0.424 | 151 |
| 0.45 | 175 | 108 | 0.617 | 0.634 | 0.424 | 151 |
| 0.50 | 175 | 108 | 0.617 | 0.634 | 0.424 | 151 |
| 0.55 | 175 | 108 | 0.617 | 0.634 | 0.424 | 151 |
| 0.60 | 175 | 108 | 0.617 | 0.634 | 0.424 | 151 |
| 0.65 | 175 | 108 | 0.617 | 0.634 | 0.424 | 151 |
| 0.70 | 135 | 101 | 0.748 | 0.570 | 0.374 | 158 |
| 0.75 | 106 | 94 | 0.887 | 0.463 | 0.280 | 132 |
| 0.80 | 35 | 33 | 0.943 | 0.128 | 0.064 | 31 |
| 0.85 | 0 | 0 | 0.000 | 0.000 | 0.000 | 0 |
| 0.90 | 0 | 0 | 0.000 | 0.000 | 0.000 | 0 |
| 0.95 | 0 | 0 | 0.000 | 0.000 | 0.000 | 0 |

## Best Operating Point

The best DAG reuse point by net saved steps is threshold `0.70`: reuse precision `0.748`, correct step recall `0.570`, compression gain `0.374`, net saved steps `158`.

## Dictionary Compression Summary

| Candidate Count | Raw Steps | Compressed Units | Macro Uses | Covered Step Rate | Compression Ratio | Compression Gain |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 514 | 193 | 139 | 0.895 | 0.375 | 0.625 |

## Top Discovered Subworkflows

| Task | Sequence | Length | Occurrences | Trace Support | Min Step Prob. | Success Rate | Value |
|---|---|---:|---:|---:|---:|---:|---:|
| data_analysis | clean_data -> fit_model -> evaluate_model -> plot_results | 4 | 37 | 37 | 0.773 | 0.973 | 83.505 |
| research | extract -> verify -> synthesize -> final | 4 | 38 | 38 | 0.767 | 0.947 | 82.835 |
| data_analysis | load_data -> clean_data -> fit_model -> evaluate_model | 4 | 37 | 37 | 0.773 | 0.919 | 78.866 |
| data_analysis | planner -> load_data -> clean_data -> fit_model | 4 | 39 | 39 | 0.704 | 0.923 | 76.070 |
| coding | planner -> inspect_code -> edit_code -> run_tests | 4 | 40 | 40 | 0.735 | 0.850 | 74.920 |
| customer_service | planner -> lookup_account -> search_catalog -> update_record | 4 | 40 | 40 | 0.761 | 0.775 | 70.817 |
| customer_service | search_catalog -> update_record -> send_message -> verify | 4 | 37 | 37 | 0.743 | 0.838 | 69.059 |
| customer_service | lookup_account -> search_catalog -> update_record -> send_message | 4 | 36 | 36 | 0.737 | 0.861 | 68.576 |
| customer_service | update_record -> send_message -> verify -> final | 4 | 36 | 36 | 0.701 | 0.833 | 63.084 |
| research | planner -> search -> browse -> extract | 4 | 33 | 33 | 0.691 | 0.909 | 62.165 |

## New Artifacts

- `outputs/tables/dag_subworkflows.csv`
- `outputs/tables/dag_workflow_reuse.csv`
- `outputs/tables/dag_compression_summary.csv`
- `outputs/figures/dag_reuse_compression.png`
- `outputs/figures/dag_subworkflow_discovery.png`
- `outputs/increments/dag_workflow_reuse_e2e_report.md`

## Interpretation

This increment changes the role of DAG from a next-action predictor to a workflow-structure miner. The best DAG paths are not just accurate one-step transitions; they are repeated, stable, compressible fragments that can become reusable workflow units.
