# Future Work: Outcomes, Shared Representations, and Executable Reuse

Reading edition of the [frozen v1.1.0 source](https://github.com/Suyu210/Probabilistic-Agent-Workflow-Modeling/blob/v1.1.0/docs/08_future_work.md). Only mathematical rendering syntax and relative links have been adapted.

The next experiment needs independent workflow outcomes. The current repository contains count models and offline fragment analysis; neural training, benchmark adapters, and online execution are still at the design stage. The existing models remain controls for the proposed extensions.

## 1. A Shared Representation with More Than One Target

The small-model proposal asks whether one representation of a trace prefix can support next-action prediction, stability assessment, segment boundaries, and reuse value under a fixed data and compute budget.

To predict $A_t$, use only previous events and pre-action context:

```math
z_t=f_\theta(e_{\lt t},\text{observable context}_t).
```

Proposed heads output an action distribution, a stability score, a boundary score, and a value estimate. A GRU or small Transformer with hidden size 128 or 256 is an initial candidate; a two-layer Transformer is a possible starting point, not an established optimum.

## 2. Functional Specification

| Requirement | Planned verification |
|---|---|
| Optional model; default experiment unchanged | Regression outputs retain all seven current rows and artifacts |
| Deterministic vocabulary, sequence encoding, prefix batching | Fixture and split tests; no target-action leakage |
| Shared encoder and action head | Probabilities compatible with existing evaluation interface |
| Stability and boundary heads | Independently specified labels; precision/recall/F1 |
| Reuse-value head | Predicted versus observed cost/outcome; retain proxy labels separately |
| AppWorld event adapter | A small executed task export parses through the existing pipeline |
| Comparable outputs | Same task split, catalog, metrics, and macro candidates where applicable |
| Training and evaluation entry points | Reproducible runs, tests, prediction outputs, tables, figures, and a neural-versus-count-model report |

A minimal PyTorch implementation would remain optional. The initial study is intended to fit a laptop-scale workflow; hardware feasibility and training time still need measurement. Existing models, default behavior, and artifacts remain available.

## 3. Data and Label Requirements

The current 1,713 synthetic events suffice for interface checks, not a neural generalization claim. Obtain benchmark traces by executing tasks, logging API calls and feedback, mapping to the event schema, and separately recording final task success and macro outcomes.

AppWorld is the first planned environment. BFCL and ToolBench remain tool-use comparison candidates; WebLINX, Mind2Web, WorkArena, BrowserGym/AgentLab, OSWorld, and the tau-bench family are longer-term candidates from the project plans. These names identify possible follow-up studies, not available adapters or compatible datasets. Their event schemas, versions, licenses, and evaluation units must be checked when an integration is selected.

Train/dev/test splits should separate tasks or traces. Vocabularies and dictionaries come from training data or an explicitly known catalog; dev selects hyperparameters, thresholds, and weights; test evaluates the fixed choices. The first external-data check retains the original targets of beating majority on both accuracy and macro recall and reporting per-tool diagnostics for every tool with at least five test examples.

Teacher labels can initialize a prototype:

```math
y_{\rm stable}=\mathbf1[H(q_{\rm graph})\leq h_0,\ \mathrm{support}\geq k].
```

Boundaries may come from mined fragments and value from saved-unit proxies. These are weak labels. Matching a teacher does not independently validate safety; successful execution labels are required for the stronger outcome-aligned claim.

## 4. Model and Data Budgets

| Exploratory budget | Indicative step count | Purpose |
|---|---:|---|
| 0.1M-1M parameters | 10,000-50,000 | Small action-prediction feasibility study |
| 1M-5M parameters | 50,000-200,000 | Shared multi-task representation |
| Pretrained model with adapters: 1B-7B base, 5M-50M trainable | 100,000+ high-quality trace steps | Later language/API-semantic study |

The original first-prototype range was approximately **0.5M-5M parameters**; the smaller row allows a preliminary feasibility run. These are design estimates, not sample-complexity guarantees or measured hardware requirements. The pretrained-model route is outside the next minimal study.

Possible objective:

```math
\mathcal L=\lambda_a\mathrm{CE}(A)
+\lambda_s\mathrm{BCE}(Y_{\rm stable})
+\lambda_b\mathrm{BCE}(Y_{\rm boundary})
+\lambda_v\mathrm{MSE}(V).
```

For reliable reuse, replace or supplement teacher stability with independent workflow outcomes. Multi-task learning can cause negative transfer; an action-only encoder and outcome-aware encoder with matched budgets are required controls.

## 5. The First Executable Comparison

1. Audit pre-action observability and build a tiny executable benchmark export.
2. Establish train/dev/test splits, strong state-only and tuned-cascade controls, and trace-level uncertainty estimates.
3. Add deterministic sequence encoding and an optional action-only encoder.
4. Add stability, boundary, and value heads with provenance for every label.
5. Compare executable reuse at fixed failure risk and task-success tolerance.

The implementation deliverables are preserved baseline behavior, reproducible training, converted prediction outputs, a functioning external-data adapter, and reports separating synthetic, teacher-label, and execution evidence.

The empirical goals remain improvements in accuracy and macro recall, better NLL/Brier, positive gain on the disagreement subset, and workflow utility at least as good as the cascade, followed by replication on external data. A gain in one core metric would justify closer investigation, while a negative result still requires a complete comparison and error analysis. Beating a baseline is a hypothesis rather than a condition for reporting the experiment.

## 6. Workflow Measurements Still Needed

The prediction comparison retains accuracy, macro/per-tool recall, top-k accuracy, NLL, Brier, calibration, and disagreement accuracy. The workflow comparison needs stability precision/recall, subworkflow boundary F1, reuse precision, correct step recall, compression gain, and net saved steps. Independent fragment labels or explicit equivalence rules are needed for discovery F1.

For execution value, measure risk versus coverage, task success, failure under reuse, actual planner calls, tokens, and latency. Macros still execute their internal API calls, so representation savings and avoided tool calls must be counted separately. A matched-risk comparison should report coverage at a fixed reuse-precision constraint, such as the previously proposed 0.80, with the constraint selected on dev data.

Earlier specifications also called for diagnostics that are not yet produced in full:

| Diagnostic | Current state and remaining work |
|---|---|
| `mean_entropy` and `low_entropy_context_rate` | Per-context entropy and support are exported; these aggregate metrics still need a defined weighting rule and entropy threshold |
| Unified entropy heatmap | The existing context plot is a support/confidence/entropy scatter; a heatmap is still optional work |
| State-conditioned workflow graph | The current DAG is indexed by task and action prefix; a graph with explicit state-conditioned applicability remains to be designed |
| Phase-flow Sankey | Optional visualization of observed phase transitions, not currently generated |
| Success-cost Pareto curve | Requires independently observed success and measured resource costs |
| State entropy versus failure | Requires outcome labels; the proposed correlation may fail and must be tested rather than assumed |
| Graph depth, breadth, and dispersion | Definitions and comparisons must account for task difficulty and success; see [Evaluation](04_evaluation.md) |

The existing fragment, reuse, and compression figures cover the original subworkflow-visualization direction. The optional views above would answer different questions rather than replace those figures.

## 7. From Fragments to Cached Workflows

The original DAG plan went beyond repeated action strings. It proposed learning environment dynamics $P(s'\mid s,a)$ and success probabilities, extracting high-probability state paths, and compressing or pruning loops and recovery branches into candidate DAGs. The implemented bounded-prefix graph uses action order instead; it does not estimate those dynamics or perform general dependency-graph discovery.

That earlier execution-oriented route remains a separate design direction. It would need state preconditions, tool arguments, termination, failure recovery, and validation of whether a fragment is applicable. The associated questions are which workflows are worth caching, which can become callable composite tools or meta-tools, and which can transfer between task types. HMMs or learned state clustering are possible alternatives to the hand-built state representation, also unimplemented.

Richer state candidates include a subgoal or milestone, tool-result summaries, resource availability, and permissions, provided each is observable before the action. The earlier architecture also proposed `remaining_steps_bucket`, `tool_error_count_bucket`, `retrieval_result_count_bucket`, `task_domain`, and `agent_role`; none is implemented in the current six-field state. An estimate of remaining steps must not use the actual future trace length. Each candidate needs an ablation against the increased sparsity of the state space rather than an assumed benefit from adding features.

Confidence-gated replanning would connect workflow selection to an actual planner. A proposed cost-sensitive rule is

```math
a^*=\arg\max_a\{P(\mathrm{success}\mid s,a)-\lambda\,\mathrm{Cost}(a)-\mu\,\mathrm{Risk}(a)\},
```

with defined units, nonnegative weights, and estimates for all three terms. This differs from predicting the action most frequent in the logs. Testing it requires a success model and execution costs that the current corpus does not provide.

## 8. Resource and Iteration Costs

The initial motivation included token, latency, storage, and compute costs. A fuller comparison would account for the workflow dictionary, cache lookup and maintenance, model storage, execution, and replanning. Success, cost, and flexibility can then be examined as a multi-objective trade-off. Hierarchical storage allocation and application-driven resource orchestration remain longer-term mathematical extensions of that resource question.

The original utility proposal was

```math
U=\mathrm{saved\_steps}\,C_{\rm step}
+\mathrm{saved\_tokens}\,C_{\rm token}
-\mathrm{wrong\_reuse}\,C_{\rm fail}.
```

It needs explicit cost units and weights, including a check that saved decisions and tokens do not count the same benefit twice. The current saved-step and token quantities use assumed costs; real resource savings have not been measured.

Another open claim is whether joint modeling reduces tuning effort. Testing it requires recording validation runs, manual rules, hyperparameters, and wall-clock effort to reach the same target. Adding these heterogeneous counts into one score would need explicit weights. The current one-pass count estimators provide no evidence of faster optimization convergence or a shorter tuning process.
