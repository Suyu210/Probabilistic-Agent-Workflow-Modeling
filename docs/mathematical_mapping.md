# Domain-to-Math Mapping

## 1. Event Log View

An AI agent run is treated as an event log, analogous to process mining:

```text
tau_i = (e_0, e_1, ..., e_T)
```

Each event contains a normalized tool/action label and observable context:

```text
e_t = (trace_id, t, task_type, phase, tool_type, status, evidence, budget, cost)
```

The project does not model private prompt text or tool payloads. It models the observable workflow skeleton.

## 2. State Abstraction

The first-stage state is a discrete tuple:

```text
s_t = (
  task_type,
  current_phase,
  previous_tool_type,
  error_flag,
  evidence_flag,
  budget_bucket
)
```

This is intentionally interpretable. The state is neither a full environment state nor a latent neural embedding. It is a compact summary that asks: "Given this workflow situation, what tool usually comes next?"

## 3. Supervised Prediction Problem

For each event, construct a training example:

```text
x_t = s_t
y_t = a_t
```

where `a_t` is the current normalized tool type.

The simplest model estimates:

```text
P(a | s) = (N(s, a) + alpha) / (sum_a N(s, a) + alpha * |A|)
```

`alpha` is Laplace smoothing. It prevents unseen actions from receiving zero probability.

## 4. Baselines

### Majority Baseline

```text
P(a) = N(a) / N
```

This tests whether the task is trivial because one tool dominates.

### Bigram Action Model

```text
P(a_t | a_{t-1})
```

This tests whether the previous tool alone is enough.

### First-Order State Model

```text
P(a_t | s_t)
```

This is the main stage-1 model.

### Second-Order State Model

```text
P(a_t | s_{t-1}, s_t)
```

This tests whether a short state history adds value. It backs off to `P(a_t | s_t)` when the pair is unseen.

## 5. Accuracy and Recall

Accuracy is the overall next-action hit rate:

```text
accuracy = (# correct predictions) / (# test examples)
```

Recall for one tool class `c` is:

```text
recall_c = TP_c / (TP_c + FN_c)
```

Macro recall is the average recall across observed tool classes:

```text
macro_recall = (1 / |C|) * sum_c recall_c
```

Why recall is core:

- A model can have high accuracy by overpredicting frequent tools.
- Workflow reuse should not ignore rare but important tools such as verification, recovery, or update actions.
- Per-tool recall identifies which phases need a better state abstraction.

## 6. Probabilistic Quality

Negative log likelihood:

```text
NLL = -(1/N) * sum_i log P(y_i | s_i)
```

Brier score for multi-class predictions:

```text
Brier = (1/N) * sum_i sum_c (p_{i,c} - 1[y_i = c])^2
```

These evaluate the quality of the full probability distribution, not only the top prediction.

## 7. Confidence

State confidence is defined as:

```text
conf(s) = max_a P(a | s)
```

High confidence means the model sees one action as strongly dominant in the current state. Low confidence means the state is ambiguous.

## 8. Confidence-Gated Reuse

The decision rule is:

```text
reuse if conf(s_t) >= theta
otherwise replan with LLM
```

For a threshold `theta`, the experiment estimates:

```text
reuse_coverage(theta) = reused_examples / all_examples
gated_accuracy(theta) = correct_reuse / reused_examples
correct_reuse_recall(theta) = correct_reuse / all_examples
false_reuse_rate(theta) = wrong_reuse / reused_examples
```

The project also computes conservative macro recall by treating non-reused examples as false negatives. This prevents a high threshold from looking good merely because it refuses most examples.

## 9. Cost Model

Let:

```text
C_plan = token cost of one LLM replanning call
C_wrong = penalty for wrong workflow reuse
```

Then:

```text
gross_savings = reused_examples * C_plan
penalty = wrong_reuse * C_wrong
net_savings = gross_savings - penalty
```

This is a theoretical value estimate. It should be replaced by measured token/latency logs in a real agent deployment.

## 10. Stage-2 DAG Extension

After the state model is validated, high-probability transitions can be collected:

```text
E_high = { (s_i, a, s_j) | P(s_j | s_i, a) >= theta }
```

Candidate subworkflows are paths of high-confidence transitions:

```text
s_0 -> a_0 -> s_1 -> a_1 -> ... -> s_k
```

A reusable DAG candidate can be scored as:

```text
value(G_sub) = reuse_rate * saved_cost - failure_penalty
```

This repository stops before implementing full DAG extraction, but the outputs are designed to feed that second stage.

