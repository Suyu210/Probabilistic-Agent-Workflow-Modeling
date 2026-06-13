# Unified Probabilistic Workflow Graph E2E Increment

Date: 2026-06-13  
Status: implemented and validated  
Scope: additive model, evaluation, tests, visualizations, and reports

## Requirement

Add a unified probabilistic workflow graph method that combines agent state and workflow-prefix information in one decision space:

```text
P(a_t | s_t, p_t)
```

The method must preserve all existing baselines and DAG outputs, then add a fair comparison against a two-stage cascade:

```text
state_markov + dag_workflow_graph + conflict rule
```

## Why This Is Different From Cascade

The cascade combines two already-made decisions:

```text
q_cascade(a | s,p) = g(q_state(a|s), q_dag(a|p))
```

The unified model combines evidence before the decision:

```text
q_unified(a | s,p)
= lambda_joint q(a|s,p)
+ lambda_state q(a|s)
+ lambda_prefix q(a|p)
+ lambda_global q(a)
```

First-principles distinction:

```text
cascade = decision fusion
unified = sufficient-statistic fusion
```

This matters most when state and prefix disagree or when the conditional interaction is informative.

## Implementation

New model:

```text
src/agent_flow_miner/unified_model.py
```

New classes:

- `CascadeStateDagModel`
- `StateConditionedWorkflowGraphModel`

New evaluation outputs:

- `conditional_information_rows`
- `conflict_gain_rows`
- `metric_delta_rows`

New workflow-mining outputs:

- generic stable-window reuse for state-aware probabilistic models
- probabilistic subworkflow discovery
- cascade-vs-fusion compression summaries

## E2E Results

Default run:

```text
python -m agent_flow_miner.cli run
```

Data:

```text
events = 1713
train examples = 1199
test examples = 514
```

Best model:

```text
state_conditioned_workflow_graph
```

## Prediction Comparison

| Model | Accuracy | Macro Recall | NLL | Brier |
|---|---:|---:|---:|---:|
| cascade_state_dag | 0.944 | 0.955 | 0.531 | 0.175 |
| state_conditioned_workflow_graph | 0.963 | 0.976 | 0.481 | 0.151 |

Fusion deltas:

| Metric | Delta |
|---|---:|
| Accuracy | +0.019 |
| Macro recall | +0.021 |
| Top-k accuracy | +0.002 |
| NLL improvement | +0.050 |
| Brier improvement | +0.024 |

Interpretation: the unified model improves both core goals, accuracy and macro recall, while also improving probabilistic calibration losses.

## Information-Gain Check

| Quantity | Value |
|---|---:|
| H(A\|S) | 0.024 |
| H(A\|P) | 0.220 |
| H(A\|S,P) | 0.016 |
| I(A;P\|S) | 0.008 |
| I(A;S\|P) | 0.204 |

Interpretation:

- `H(A|S,P)` is lower than both one-coordinate entropies.
- `I(A;S|P)` is strongly positive, so state remains useful after workflow prefix is known.
- `I(A;P|S)` is positive but small in the synthetic traces, so prefix adds some extra next-action information beyond state.

## Conflict Stress Test

Conflict subset:

```text
state_prediction != dag_prediction
```

Result:

| Metric | Value |
|---|---:|
| Conflict examples | 73 |
| Conflict rate | 0.142 |
| Cascade conflict accuracy | 0.603 |
| Fusion conflict accuracy | 0.740 |
| Conflict gain | +0.137 |

This is the strongest evidence for the unified method's unique value. It handles disagreement between state and DAG evidence better than a post-hoc conflict rule.

## Workflow Reuse And Compression

Stable-window reuse:

| Method | Reuse Precision | Correct Step Recall | Compression Gain | Net Saved Steps |
|---|---:|---:|---:|---:|
| Cascade | 1.000 | 0.860 | 0.605 | 311 |
| Unified | 1.000 | 0.829 | 0.582 | 299 |

Dictionary-style compression:

| Method | Compression Gain | Covered Step Rate |
|---|---:|---:|
| Cascade | 0.646 | 0.909 |
| Unified | 0.646 | 0.909 |

Interpretation: in this synthetic dataset, fusion does not yet beat the cascade on workflow-level utility. The current unique benefit is prediction/conflict/information quality, not stronger compression.

## Visualizations

Generated figures:

- `outputs/figures/fusion_vs_cascade_value.png`
- `outputs/figures/unified_information_gain.png`
- `outputs/figures/fusion_cascade_reuse_comparison.png`
- `outputs/figures/unified_context_stability.png`
- `outputs/figures/unified_subworkflow_discovery.png`

## Scientific Conclusion

Supported:

- The unified model improves next-action prediction over a two-stage cascade.
- It improves macro recall, so the gain is not only from frequent tools.
- It improves NLL and Brier score, so probability quality improves.
- It performs better on state-DAG conflict examples.
- Joint state-prefix entropy is lower than either one-coordinate entropy.

Not yet supported:

- It does not currently improve best workflow stable-window utility over the cascade.
- It does not currently improve dictionary compression over the cascade.

Research implication:

```text
The unified probabilistic graph is valuable as a decision model and conflict-resolution model.
Its workflow-reuse advantage remains a future empirical question requiring real traces, richer states, or learned backoff weights.
```

## Verification

```powershell
python -m pytest -q
python -m agent_flow_miner.cli run
```

Observed:

```text
15 passed
best_model = state_conditioned_workflow_graph
```
