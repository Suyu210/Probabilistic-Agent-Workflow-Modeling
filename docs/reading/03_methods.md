# Methods: From Context Counts to Workflow Fragments

Reading edition of the [frozen v1.1.0 source](https://github.com/Suyu210/Probabilistic-Agent-Workflow-Modeling/blob/v1.1.0/docs/03_methods.md). Only mathematical rendering syntax and relative links have been adapted.

## 1. Seven Models, One Prediction Interface

Each model exposes `fit(examples)` and `predict_proba(example)`. The target is a normalized tool type, not an argument-bearing API call. Ties in the top-one prediction choose the lexicographically larger label; the top-k helper uses ascending labels to break ties. This historical behavior is retained.

| Model ID | Conditional information | Default smoothing | Fallback |
|---|---|---:|---|
| `majority` | Global action counts | 1.0 | Global |
| `bigram_previous_tool` | Previous tool | 1.0 | Global |
| `state_markov` | Six-field state | 0.5 | Global |
| `second_order_state` | Previous and current state | 0.5 | State, then global |
| `dag_workflow_graph` | Task and longest observed suffix, up to four actions | 0.5 | Shorter suffix, task prior, global |
| `cascade_state_dag` | Two expert outputs and fixed gates | 0.5 in experts | Convex combination |
| `state_conditioned_workflow_graph` | Joint state/task/suffix counts and backoff experts | 0.5 | Support-dependent convex combination |

Counts are reset on each fit. The experiment supplies a fixed closed action vocabulary. The names and estimation rules of all seven models are preserved.

## 2. Prefix and Joint Algorithms

For every training example, count suffixes of lengths $0,\ldots,\min(d,t)$. The DAG estimator selects the longest observed context. An unseen task backs off to global frequencies.

The joint estimator searches suffixes from longest to shortest and selects the first joint context with support at least 2. If none meets the support threshold, it uses the longest observed sparse context. Otherwise, no joint distribution is available.

| Joint context | Joint weight | State weight | Prefix weight | Global weight |
|---|---:|---:|---:|---:|
| Support at least 2 | 0.62 | 0.23 | 0.12 | 0.03 |
| Observed but sparse | 0.35 | 0.35 | 0.25 | 0.05 |
| Missing | 0 | 0.55 | 0.35 | 0.10 |

The cascade fits state and DAG models independently. Its first matching rule sets the weights:

| Rule | State | DAG | Global |
|---|---:|---:|---:|
| Top actions agree | 0.60 | 0.35 | 0.05 |
| Otherwise, state confidence at least 0.70 | 0.78 | 0.17 | 0.05 |
| Otherwise, DAG confidence at least 0.70 | 0.20 | 0.75 | 0.05 |
| Otherwise | 0.48 | 0.47 | 0.05 |

Both methods are explicit heuristics for combining conditional estimates. There is no learned gating network, iterative optimizer, or convergence-rate experiment.

## 3. Discovering Subworkflows

A candidate is $(\text{task},w)$ with contiguous action sequence $w=(a_1,\ldots,a_\ell)$, typically $2\leq\ell\leq4$.

**DAG mining:** consider expansion paths with count at least 3, then require at least 3 occurrences and minimum conditional step probability at least 0.55. For multi-action candidates, the first action is treated as the path's starting context; the probability product covers subsequent transitions. It is not the unconditional probability of the whole fragment.

For each candidate, record occurrence count, number of distinct supporting traces, path-product score, minimum step probability, mean sampled token cost, and fraction of occurrences whose events all have successful status. The latter is not final task success.

The ranking heuristic is

```math
V(w)=\mathrm{traceSupport}(w)(\ell-1)
\min_jq_j\max(\mathrm{eventSuccessRate}(w),0.01).
```

Keep at most 50 candidates. The success-rate floor is part of a heuristic, not a safety threshold.

**State-aware mining:** enumerate repeated windows in the training set, score their actual actions at their actual states, and retain sequences with at least one window whose every probability exceeds 0.50. Multiply the ranking score above by the fraction of occurrences passing that test. Average path products and the minimum probability are calculated over passing occurrences. Occurrence counts and event success include all occurrences. The exported dictionary is still grouped by task and action sequence, not by an executable state precondition.

## 4. Three Different Workflow Measurements

### 4.1 Forward DAG Proposal Replay

Starting from a test prefix, greedily append the most probable action while its probability exceeds $\theta$, for at most four steps. Reject proposals shorter than two. Compare the proposed sequence to the actual logged continuation.

If the match is exact, advance by the macro length; otherwise count a wrong proposal and advance one step. Placement is non-overlapping after successful matches. This is a forward proposal followed by **offline exact-match scoring**, not execution. A valid alternative sequence will still count as a mismatch.

The threshold is a minimum **conditional next-action probability** at every proposed step. It is obtained from smoothed counts, not physical time, a task-completion probability, or an optimizer iteration. Increasing it may reduce incorrect proposals but also rejects reusable opportunities. Even if every factor exceeds $\theta$, a length-$\ell$ product is only bounded by $\theta^\ell$ under the model's sequential factorization, not by $\theta$.

### 4.2 Retrospective Supported Windows

For cascade and joint models, scan observed test windows from length four down to two. Accept a window only if the model assigns each **observed** action probability at least $\theta$ at its **observed future state**. Replace the accepted window by one representation unit.

Every accepted window is counted as correct by construction. Thus `reuse_precision=1` when proposals exist is an accounting identity, not a measured deployment guarantee. This diagnostic avoids fabricating a future environment state, but cannot validate prospective reuse.

The generic rollout helper updates action history without updating state. It must not be interpreted as an environment simulator for state-conditioned models.

### 4.3 Dictionary Compression

Mine the dictionary on training traces. For each test position, select the longest exactly matching task-specific candidate (ties use value and sequence ordering), replace it by one unit, and advance. Otherwise retain the original action.

If there are $N$ raw steps and $U$ compressed units:

```math
\mathrm{compressionRatio}=U/N,\qquad
\mathrm{compressionGain}=1-U/N.
```

Coverage is the fraction of raw steps contained in matched macros. A macro of length $\ell$ replaces $\ell$ planning/representation units with one, but does **not** eliminate its internal API calls.

The broader compression idea is the minimum-description-length objective

```math
\min_G\;L(G)+L(D\mid G),
```

where $L(G)$ encodes the workflow dictionary and $L(D\mid G)$ encodes the traces using it. The current unit count omits dictionary storage and encoding overhead; it measures representation reduction rather than optimizing this full objective. A large dictionary can cover more traces while costing more to store.

## 5. Strategy and Complexity

| Choice | Benefit | Cost or assumption |
|---|---|---|
| Explicit state | Interpretable pooling | Hand-chosen fields; phase may be highly informative |
| Bounded suffix | Uses sequence order without unbounded histories | Longest contexts can be sparse |
| Joint counts | Captures conditional interactions | More contexts; fixed smoothing and mixing bias |
| Fixed cascade | Transparent comparison | Cannot generally recover interactions from identical expert outputs |
| Frequent contiguous macros | Inspectable candidates and matching | No arbitrary branches, concurrency, or verified preconditions |

Let $N$ be the number of examples, $K$ the vocabulary size, $d$ maximum suffix depth, $J$ observed contexts, $L$ maximum macro length, and $C$ candidate count. Treating short context keys as fixed-size, count-model fitting is $O(N)$ for state-only and $O(Nd)$ for prefix/joint models; prediction is $O(K)$ or $O(d+K)$. Counters store only observed labels, at most $O(JK)$ entries. Python tuple creation and hashing add up to $O(d^2)$ work per example if $d$ is allowed to grow.

DAG candidate statistics rescan traces per candidate, approximately $O(CNL)$; state-aware mining enumerates and scores windows, with a conservative $O(NL^2(d+K))$ bound. Greedy dictionary matching costs up to $O(NCL)$. Full histories are materialized in examples, costing $\sum_i O(T_i^2)$ action references. The implementation is intended for small offline corpora, not streaming-scale optimization.

These are implementation-level bounds, not measured speedups. No GPU comparison or faster convergence result is reported.

## 6. Implementation and Use Cases

| Subsystem | Modules | Cooperation |
|---|---|---|
| Data and normalization | [schema](../../src/pawm/schema.py), [load_data](../../src/pawm/load_data.py), [sample_data](../../src/pawm/sample_data.py) | Generate or read events without calling real tools |
| Representation | [state_abstraction](../../src/pawm/state_abstraction.py) | Sort each trace, construct pre-action state/history and labels |
| Probability estimation | [models](../../src/pawm/models.py), [dag_model](../../src/pawm/dag_model.py), [unified_model](../../src/pawm/unified_model.py) | Fit all models on the same training split |
| Workflow analysis | [workflow_mining](../../src/pawm/workflow_mining.py) | Discover candidates, replay DAG proposals, score observed windows, compress traces |
| Evidence | [evaluation](../../src/pawm/evaluation.py), [visualization](../../src/pawm/visualization.py) | Compute metrics and draw inspectable diagnostics |
| Execution | [experiment](../../src/pawm/experiment.py), [CLI](../../src/pawm/cli.py) | Orchestrate and write tables, figures, and reports |

**Predict a tool:** input file → normalized events → examples → trace split → fitted distribution → prediction metrics.

**Inspect stability:** joint counts → support and smoothed distribution → confidence/entropy rows → scatter. This describes training contexts, not test-time task success.

**Find and evaluate a macro:** training contexts → repeated candidates → fixed dictionary → held-out matching/compression. Forward DAG replay is a separate evaluation.

**Explain fusion:** same held-out examples → state/DAG predictions → disagreement subset → cascade/joint correctness; training counts separately supply information diagnostics.

**Integrate another dataset:** an external adapter must export the documented event schema and observable context. The current loader is not an AppWorld integration. No remote service is contacted by the experiment.
