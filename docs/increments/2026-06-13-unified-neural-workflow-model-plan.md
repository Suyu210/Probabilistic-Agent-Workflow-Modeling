# Increment Plan: Unified Neural Workflow Model

Date: 2026-06-13  
Status: planned  
Scope: new requirement analysis and staged implementation plan  
Compatibility: additive only; existing probabilistic baselines, DAG, cascade, and unified graph remain unchanged.

## 1. Increment Goal

This increment records the next-stage research and engineering plan:

```text
Validate whether a small AI sequence model can learn one shared workflow representation
for next-action prediction, stability detection, subworkflow discovery, and reuse/compression scoring.
```

The macro idea is:

```text
from explicit graph probability:
  P(a_t | s_t, p_t)

to learned workflow representation:
  z_t = f_theta(e_1, ..., e_t)
```

The model should not be introduced as a replacement for the current system. It should be introduced as a new opt-in model and compared against all existing baselines.

## 2. Why This Is A New Requirement

The current project separates the research object into explicit components:

| Existing component | What it learns |
|---|---|
| `state_markov` | local state decision `P(a|s)` |
| `dag_workflow_graph` | workflow prefix decision `P(a|p)` |
| `cascade_state_dag` | post-hoc decision fusion |
| `state_conditioned_workflow_graph` | explicit joint probability `P(a|s,p)` |

The new requirement asks whether all these signals can be learned through one shared representation:

```text
trace prefix -> z_t -> multiple related decisions
```

This is a meaningful next step because prediction, stability, and reuse are tightly coupled tasks. A model that learns them jointly may reduce duplicated logic and improve convergence on real traces.

## 3. Architecture View

```mermaid
flowchart LR
  A["Raw trace data<br/>synthetic / AppWorld / benchmark"] --> B["Event schema adapter"]
  B --> C["Example sequence builder"]
  C --> D["Neural dataset<br/>tokenization + batching"]
  D --> E["Shared encoder<br/>GRU or small Transformer"]
  E --> F["Next-action head"]
  E --> G["Stability head"]
  E --> H["Boundary / reuse head"]
  E --> I["Reuse-value head"]
  F --> J["Prediction metrics"]
  G --> K["Stability metrics"]
  H --> L["Subworkflow metrics"]
  I --> M["Compression metrics"]
  J --> N["Comparison report"]
  K --> N
  L --> N
  M --> N
  O["Existing models<br/>baseline / DAG / cascade / unified graph"] --> N
```

## 4. Planned Subsystems

| Subsystem | Planned module | Responsibility |
|---|---|---|
| Benchmark adapter | `src/agent_flow_miner/adapters/appworld_adapter.py` | Convert AppWorld run logs to AgentFlowMiner `Event` JSONL. |
| Neural dataset | `src/agent_flow_miner/neural_dataset.py` | Build vocabularies, encode event prefixes, create train/dev/test tensors. |
| Neural model | `src/agent_flow_miner/neural_model.py` | Implement shared encoder and multi-task heads. |
| Training | `src/agent_flow_miner/neural_training.py` | Train, validate, save metrics, keep deterministic seeds. |
| Evaluation bridge | `src/agent_flow_miner/neural_evaluation.py` | Convert neural outputs into existing `Prediction` and workflow metrics. |
| Visualization | `visualization.py` extension | Add neural-vs-graph and multi-task performance figures. |
| CLI | `cli.py` extension | Add opt-in command or flag for neural experiments. |

## 5. Use Cases

### UC-1: Predict Next Tool With A Neural Workflow Encoder

```text
Input:
  trace prefix up to step t

Subsystem collaboration:
  data adapter -> Event -> Example sequence -> neural dataset -> encoder -> next-action head

Output:
  P(a_{t+1}|z_t), predicted action, confidence

Evaluation:
  accuracy, macro recall, per-tool recall, NLL, Brier
```

### UC-2: Judge Whether A Position Is Stable

```text
Input:
  trace prefix and current state

Subsystem collaboration:
  encoder -> stability head -> stability metrics

Output:
  stable_score in [0,1]

Evaluation:
  stability precision, stability recall, stability F1
```

The first version may use weak labels from existing graph entropy and support:

```text
stable = 1[entropy <= threshold and support >= k]
```

### UC-3: Discover Reusable Subworkflow Segments

```text
Input:
  sequence of encoded trace positions

Subsystem collaboration:
  encoder -> boundary/reuse head -> workflow_mining bridge -> compression evaluation

Output:
  candidate macro workflow segments

Evaluation:
  subworkflow discovery F1, reuse precision, correct step recall, compression gain
```

### UC-4: Integrate AppWorld As A Public Benchmark Source

```text
Input:
  AppWorld task execution logs

Subsystem collaboration:
  appworld_adapter -> standard Event JSONL -> existing pipeline -> neural pipeline

Output:
  benchmark-compatible trace dataset

Evaluation:
  compare current graph models and neural model on the same AppWorld split
```

## 6. Staged Delivery Plan

### Phase 0: Requirement And Design Documentation

Status: current increment.

Deliverables:

- `docs/requirements_unified_neural_workflow_model.md`
- `docs/increments/2026-06-13-unified-neural-workflow-model-plan.md`

Acceptance:

- Documents explain motivation, scope, data needs, model size, metrics, risks, and staged implementation.
- Existing code is not changed.

### Phase 1: Data Adapter And Trace Contract

Deliverables:

- AppWorld trace adapter skeleton.
- Standard JSONL export.
- Tiny fixture trace for tests.

Acceptance:

```text
python -m agent_flow_miner.cli run --raw-path data/raw/appworld_sample_traces.jsonl
```

must run through the existing non-neural pipeline.

### Phase 2: Neural Dataset And Small Model

Deliverables:

- Deterministic vocabulary.
- Prefix batching.
- Small GRU or Transformer encoder.
- Next-action head.

Acceptance:

- Model trains on synthetic data without crashing.
- Outputs can be converted to existing `Prediction` rows.
- Existing pytest suite still passes.

### Phase 3: Multi-Task Heads

Deliverables:

- Stability head.
- Boundary/reuse head.
- Reuse-value head.
- Weak-label generation from existing graph/DAG results.

Acceptance:

- Stability and boundary metrics are reported.
- Workflow reuse metrics can compare neural model against cascade and unified graph.

### Phase 4: Benchmark Evaluation And Visualization

Deliverables:

- Neural rows in `metrics.csv`.
- Neural comparison tables.
- Figures:
  - `neural_vs_graph_metrics.png`
  - `neural_stability_reuse_tradeoff.png`
  - `neural_conflict_gain.png`

Acceptance:

- Report includes both positive and negative results.
- The conclusion distinguishes synthetic smoke-test evidence from benchmark evidence.

## 7. Model Specification

Recommended first implementation:

```text
event embedding:
  task_type embedding
  phase embedding
  tool_type embedding
  status embedding
  budget_bucket embedding
  numeric features: cost_tokens, latency_ms, step_index

encoder:
  GRU or 2-layer Transformer
  hidden size: 128 or 256

heads:
  action classifier
  stability binary classifier
  boundary binary classifier
  reuse-value regressor
```

Initial parameter range:

```text
0.5M - 5M parameters
```

Training objective:

```text
L = lambda_1 CE(next_action)
  + lambda_2 BCE(stability)
  + lambda_3 BCE(boundary)
  + lambda_4 MSE(reuse_value)
```

## 8. Benchmark And Evaluation Plan

### 8.1 Data Levels

| Level | Data | Purpose |
|---|---|---|
| L0 | current synthetic traces | smoke test and regression protection |
| L1 | AppWorld small train/dev sample | first public benchmark integration |
| L2 | AppWorld broader train/dev split | real benchmark trend validation |
| L3 | BFCL / ToolBench / WebLINX | cross-benchmark generality |

### 8.2 Required Comparisons

The neural model must be compared against:

```text
majority
bigram_previous_tool
state_markov
dag_workflow_graph
cascade_state_dag
state_conditioned_workflow_graph
```

No neural result is meaningful without this ladder.

### 8.3 Core Metrics

Primary:

```text
accuracy
macro recall
```

Secondary:

```text
NLL
Brier score
per-tool recall
conflict gain
reuse precision
correct step recall
compression gain
net saved steps
```

## 9. Guardrails

1. Existing baseline behavior must remain unchanged.
2. Neural model must be opt-in.
3. Synthetic results must be labeled as smoke-test evidence.
4. AppWorld must be described as a simulated public benchmark, not actual collected user logs.
5. Train/dev/test split must happen by trace or task, never by event.
6. Negative results must be documented instead of hidden.
7. Any added dependency must be justified by the neural implementation need.

## 10. Definition Of Done For The Future Implementation

The future implementation is complete only when:

```text
1. Existing tests pass.
2. Existing E2E output still works.
3. Neural model can be enabled explicitly.
4. Neural metrics are exported beside current model metrics.
5. At least one public benchmark adapter can produce standard Event JSONL.
6. Results include accuracy, macro recall, probability quality, and workflow utility.
7. Documentation explains whether the neural model actually beats cascade/unified graph.
```

## 11. Research Interpretation

If the small model wins on next-action metrics but not workflow reuse, the conclusion is:

```text
learned representation helps local decision quality, but reuse still needs better labels or richer traces.
```

If it wins on conflict subsets and workflow reuse, the conclusion is stronger:

```text
a shared neural workflow representation captures state-prefix interactions that explicit backoff models only approximate.
```

If it does not win, the result is still useful:

```text
for current data scale, explicit probability graphs remain the better inductive bias.
```

This keeps the next stage scientifically honest and aligned with the existing project philosophy.

