# Architecture

## Module Overview

| Module | Responsibility |
|---|---|
| `schema.py` | Dataclasses for `Event`, `State`, `Example`, `Prediction`. |
| `load_data.py` | JSONL/CSV loading and normalization. |
| `state_abstraction.py` | Converts events to interpretable discrete states. |
| `models.py` | Count-based baselines and Markov-style probability models. |
| `dag_model.py` | Bounded action-prefix DAG model for workflow-order prediction. |
| `workflow_mining.py` | DAG subworkflow discovery, online macro reuse evaluation, and process compression metrics. |
| `evaluation.py` | Accuracy, recall, NLL, Brier score, calibration, threshold analysis. |
| `sample_data.py` | Deterministic synthetic trajectories for reproducible smoke tests. |
| `visualization.py` | Heatmap, network, calibration, cost/reuse, and recall charts. |
| `experiment.py` | End-to-end run orchestration and artifact writing. |
| `cli.py` | Command-line interface. |

## Data Flow

```mermaid
flowchart LR
  A["Raw JSONL/CSV trajectories"] --> B["Event normalization"]
  B --> C["State abstraction"]
  C --> D["Train/test split by trace"]
  D --> E["Baselines and Markov models"]
  D --> K["DAG workflow graph"]
  E --> F["Accuracy and recall metrics"]
  E --> G["Confidence-gated reuse analysis"]
  K --> L["Subworkflow discovery"]
  K --> M["DAG macro reuse"]
  L --> N["Process compression"]
  F --> H["Tables"]
  G --> H
  L --> H
  M --> H
  N --> H
  E --> I["Figures"]
  K --> I
  H --> J["Report"]
  I --> J
```

## Model Interface

Every model implements:

```python
fit(examples: list[Example]) -> None
predict_proba(example: Example) -> dict[str, float]
```

This keeps the evaluation code independent of model type. A future HMM, CRF, or neural sequence model can be added without changing the metrics layer.

## State Model

The core model stores counts:

```text
counts_by_state[s][a] = N(s, a)
```

and predicts:

```text
P(a | s)
```

with Laplace smoothing.

## Evaluation Design

The pipeline chooses the best model by:

```text
(macro_recall, accuracy)
```

This makes recall primary. Accuracy breaks ties. The reason is simple: a reusable workflow model that ignores low-frequency tools may look accurate but fail exactly where agents need careful planning.

## DAG Workflow-Mining Layer

The DAG layer has two parts:

```text
DAGWorkflowModel
  -> mine_reusable_subworkflows()
  -> evaluate_dag_workflow_reuse()
  -> compress_with_subworkflows()
```

`DAGWorkflowModel` estimates:

```text
P(a_t | task_type, suffix_k(action_history))
```

`workflow_mining.py` then treats high-support, high-probability DAG paths as macro candidates. This separates prediction from workflow-structure analysis while reusing the same learned DAG counts.

## Artifact Layout

```text
AgentFlowMiner/
  src/agent_flow_miner/
  tests/
  docs/
  references/
  data/
    raw/
    processed/
  outputs/
    tables/
    figures/
    report.md
```

## Extension Points

### Public Dataset Adapters

Add a new adapter that exports benchmark traces into the common event schema. The model layer should not need changes.

### Better State Abstractions

Possible additions:

- `remaining_steps_bucket`
- `tool_error_count_bucket`
- `retrieval_result_count_bucket`
- `task_domain`
- `agent_role`

Each addition should be justified by improved accuracy/recall, especially per-tool recall.

### Stage-2 DAG Mining

A DAG workflow-mining module now consumes high-probability action-prefix transitions:

```text
DAGWorkflowModel.counts_by_context
```

and mines repeated high-confidence paths into reusable subworkflow candidates. Future work can condition those DAG paths on richer state tuples:

```text
P(a_t | state_t, action_prefix_t)
```
