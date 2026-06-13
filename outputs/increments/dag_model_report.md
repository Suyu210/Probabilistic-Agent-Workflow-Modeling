# Incremental E2E Report: DAG Workflow Graph Model

## Scope

This is an incremental document. The existing baseline schemes remain unchanged: `majority`, `bigram_previous_tool`, `state_markov`, and `second_order_state` keep their original estimation logic. The new method is added as `dag_workflow_graph`.

## Model Idea

The DAG model mines bounded action-prefix subworkflows per task type. A node is an observed action history such as `planner -> search`; an edge appends one next action. Edges always increase prefix length in the visualization, so the workflow graph is acyclic. At prediction time, the model uses the longest matching suffix of the current trace history and backs off to shorter suffixes.

## Comparison

| Model | Accuracy | Macro Recall | Top-k Accuracy | NLL | Brier |
|---|---:|---:|---:|---:|---:|
| majority | 0.163 | 0.053 | 0.368 | 2.771 | 0.923 |
| bigram_previous_tool | 0.749 | 0.703 | 0.907 | 0.878 | 0.349 |
| state_markov | 0.959 | 0.969 | 0.979 | 0.417 | 0.124 |
| second_order_state | 0.957 | 0.969 | 0.977 | 0.474 | 0.148 |
| dag_workflow_graph | 0.868 | 0.927 | 0.967 | 0.797 | 0.302 |
| cascade_state_dag | 0.944 | 0.955 | 0.986 | 0.531 | 0.175 |
| state_conditioned_workflow_graph | 0.963 | 0.976 | 0.988 | 0.481 | 0.151 |

## Interpretation

- Compared with `state_markov`, DAG accuracy delta is `-0.091` and macro recall delta is `-0.042`.
- Compared with `bigram_previous_tool`, DAG improves accuracy from `0.749` to `0.868` and macro recall from `0.703` to `0.927`.
- If DAG outperforms the state model, the trace prefix contains reusable workflow-order information beyond the hand-built state tuple.
- If DAG underperforms on real data, the likely causes are prefix sparsity, cross-task workflow variation, or noisy action normalization.

## Confidence-Gated Reuse

The highest estimated net token saving occurs at threshold `0.00` with reuse coverage `1.000`, gated accuracy `0.868`, correct reuse recall `0.868`, and net token savings `453600`.

## Top DAG Edges

| Task | Source | Action | Target | Count | Probability |
|---|---|---|---|---:|---:|
| coding | TASK_PRIOR | edit_code | edit_code | 86 | 0.283 |
| coding | TASK_PRIOR | run_tests | run_tests | 85 | 0.280 |
| coding | edit_code | run_tests | edit_code -> run_tests | 76 | 0.884 |
| data_analysis | TASK_PRIOR | evaluate_model | evaluate_model | 49 | 0.162 |
| data_analysis | TASK_PRIOR | planner | planner | 49 | 0.162 |
| research | TASK_PRIOR | search | search | 48 | 0.161 |
| coding | TASK_PRIOR | planner | planner | 47 | 0.155 |
| customer_service | TASK_PRIOR | planner | planner | 46 | 0.156 |
| research | TASK_PRIOR | planner | planner | 45 | 0.151 |
| coding | TASK_PRIOR | inspect_code | inspect_code | 45 | 0.148 |

## New Artifacts

- `outputs/figures/dag_workflow_graph.png`
- `outputs/tables/dag_edges.csv`
- `outputs/tables/dag_match_depth.csv`
- `outputs/tables/dag_threshold_curve.csv`
- `outputs/increments/dag_model_report.md`

## Research Conclusion

The DAG model is a useful second-stage candidate because it tests whether reusable workflow order exists in the action sequence itself. It should be kept as a comparison model beside the state-transition model, not as a replacement for the original baselines.
