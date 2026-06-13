# Incremental Design: DAG Workflow Graph Prediction Model

Date: 2026-06-13  
Status: implemented and tested  
Scope rule: keep all existing baselines unchanged.

## 1. Why Add a DAG Model?

The first-stage model `state_markov` asks:

```text
Given the current abstract state s_t, what action a_t is most likely?
```

The DAG model asks a slightly different question:

```text
Given the action subworkflow already observed in this trace, what action should continue the workflow?
```

This tests whether reusable workflow order exists in the action sequence itself, independent of the hand-built state tuple.

## 2. What Stayed Unchanged

The following schemes are preserved as-is:

| Existing model | Status |
|---|---|
| `majority` | unchanged |
| `bigram_previous_tool` | unchanged |
| `state_markov` | unchanged |
| `second_order_state` | unchanged |

The DAG model is appended as a fifth model:

```text
dag_workflow_graph
```

## 3. Mathematical Definition

For each training example, let:

```text
h_t = (a_0, a_1, ..., a_{t-1})
```

be the action history before the current action.

For a maximum depth `d`, the DAG model collects suffix contexts:

```text
c_t^k = suffix_k(h_t), 0 <= k <= d
```

where `k = 0` is the task-level prior context. The model estimates:

```text
P(a_t | task_type, c_t^k)
```

with Laplace smoothing:

```text
P(a | task, c) = (N(task, c, a) + alpha) / (sum_a N(task, c, a) + alpha * |A|)
```

At prediction time, it uses the longest observed suffix context and backs off:

```text
c_t^d -> c_t^{d-1} -> ... -> c_t^0 -> global prior
```

## 4. Why It Is a DAG

For visualization, each node is an action-prefix context:

```text
task_type + action_prefix
```

An edge appends exactly one next action:

```text
prefix -> prefix + action
```

Because prefix length increases along every visualized edge, the graph is acyclic.

The empty prefix is labeled `TASK_PRIOR`, not `START`, because it is a backoff context representing task-level action priors rather than the true first step of a trace.

## 5. Implementation

New code:

- `src/agent_flow_miner/dag_model.py`
- `DAGWorkflowModel`
- `DAGEdge`

Changed code:

- `schema.Example` now stores `history`.
- `state_abstraction.build_examples()` records action history.
- `experiment.run_experiment()` appends `dag_workflow_graph`.
- `visualization.plot_dag_workflow_graph()` renders the mined DAG.

New outputs:

- `outputs/tables/dag_edges.csv`
- `outputs/tables/dag_match_depth.csv`
- `outputs/tables/dag_threshold_curve.csv`
- `outputs/figures/dag_workflow_graph.png`
- `outputs/increments/dag_model_report.md`

## 6. Evaluation Contract

The DAG model is evaluated with the same metrics as all other models:

- accuracy
- macro recall
- top-k accuracy
- NLL
- Brier score
- mean confidence

It also receives a DAG-specific threshold curve:

```text
outputs/tables/dag_threshold_curve.csv
```

This keeps comparison fair while preserving the original baseline definitions.

## 7. Interpretation Rule

The DAG model should not be interpreted as replacing `state_markov`.

- If it beats `state_markov`, sequence-order workflow information is stronger than the manual state abstraction.
- If it beats `bigram_previous_tool` but loses to `state_markov`, sequence order is useful but the richer state tuple still adds important context.
- If it loses to both, the DAG prefix representation is too sparse or not aligned with the dataset.

