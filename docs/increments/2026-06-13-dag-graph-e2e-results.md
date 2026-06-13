# Incremental E2E Results: DAG Workflow Graph Model

Date: 2026-06-13  
Data: deterministic synthetic trajectory corpus  
Command:

```powershell
python -m pytest -q
python -m agent_flow_miner.cli run
```

## 1. Validation

Test result:

```text
10 passed
```

The test suite now covers:

- existing state abstraction behavior,
- existing baseline model behavior,
- accuracy/recall evaluation,
- DAG longest-suffix matching,
- DAG edge construction,
- full E2E output generation.

## 2. Model Comparison

| Model | Accuracy | Macro Recall | Top-k Accuracy | NLL | Brier |
|---|---:|---:|---:|---:|---:|
| majority | 0.163 | 0.053 | 0.368 | 2.771 | 0.923 |
| bigram_previous_tool | 0.749 | 0.703 | 0.907 | 0.878 | 0.349 |
| state_markov | 0.959 | 0.969 | 0.979 | 0.417 | 0.124 |
| second_order_state | 0.957 | 0.969 | 0.977 | 0.474 | 0.148 |
| dag_workflow_graph | 0.868 | 0.927 | 0.967 | 0.797 | 0.302 |

## 3. Main Conclusion

The DAG model improves strongly over simple action-history baselines, but it does not beat the full state-transition model on the synthetic corpus.

Interpretation:

- `dag_workflow_graph` > `bigram_previous_tool`: multi-step action-prefix workflow structure is useful.
- `state_markov` > `dag_workflow_graph`: the richer state tuple still captures task phase, error, evidence, and budget context that action order alone misses.
- Therefore, DAG should be retained as a second-stage workflow-reuse model and comparison method, not used to replace the state model.

## 4. Accuracy and Recall Analysis

Accuracy delta:

```text
dag_workflow_graph - state_markov = -0.091
dag_workflow_graph - bigram_previous_tool = +0.119
```

Macro recall delta:

```text
dag_workflow_graph - state_markov = -0.042
dag_workflow_graph - bigram_previous_tool = +0.224
```

This is a useful result: DAG captures reusable order better than one-step bigram, while the manually designed state remains the best predictor in the current stage.

## 5. Confidence-Gated Reuse

For the DAG model, the best estimated net token saving occurred at:

```text
threshold = 0.00
reuse_coverage = 1.000
gated_accuracy = 0.868
correct_reuse_recall = 0.868
net_token_savings = 453600
```

This suggests the DAG model is less well calibrated for threshold gating than `state_markov` in the current synthetic dataset. It still has high recall, but its confidence estimates are less selective.

## 6. New Artifacts

| Artifact | Purpose |
|---|---|
| `outputs/figures/dag_workflow_graph.png` | Visualizes mined action-prefix DAG transitions. |
| `outputs/tables/dag_edges.csv` | Lists DAG edges with counts and probabilities. |
| `outputs/tables/dag_match_depth.csv` | Shows which history depth each test example matched. |
| `outputs/tables/dag_threshold_curve.csv` | DAG-specific confidence-gated reuse curve. |
| `outputs/increments/dag_model_report.md` | Generated incremental E2E comparison report. |

## 7. Research Implication

The DAG graph method is now empirically positioned:

```text
majority < bigram < DAG workflow graph < state Markov
```

for the current corpus.

That ordering supports the project thesis: reusable workflow structure exists, but action sequence alone is not enough. A strong next phase should combine:

```text
state confidence + DAG subworkflow extraction
```

rather than choosing one representation exclusively.

