# Problem: Repeated Decisions in Tool-Using Agents

## 1. The Practical Question

A coding agent often follows inspection, editing, and testing with another round of editing or finalization. Repeating a planner call at every familiar position may be unnecessary. Yet two identical action sequences can require different continuations: successful tests and failed tests are different situations even when the tool names match.

This produces two linked but distinct questions:

1. **Behavior prediction:** given the information available before an action, what normalized tool type will the logged agent choose?
2. **Workflow reuse:** can a sequence be treated as one planning unit without losing the information needed for safe execution?

The first question has labels in ordinary traces. The second needs a definition of success, failure cost, and often an executable environment. The current implementation answers the first and measures offline proxies for the second.

## 2. The Gap

A frequency baseline ignores context. A previous-tool model captures local order but loses task phase and execution outcome. A hand-built state can retain these signals but lose longer sequential context. A workflow-prefix model preserves order but may merge situations with different permissions, evidence, or errors.

Combining the outputs of two predictors need not recover interactions already discarded by each predictor. Joint conditioning is therefore worth testing. However, larger context spaces split the available observations into smaller groups. Additional information and additional estimation error must both be considered.

There is a further gap: a representation sufficient to predict the next tool need not predict whether an entire macro can succeed. This motivates the [decision-sufficiency analysis](06_decision_sufficiency.md), rather than interpreting high next-tool accuracy as proof of reliable automation.

This is a project-level research gap, not a claim that workflow reuse or joint conditional modeling is new to the literature. [Related work](07_related_work.md) identifies the relevant established ideas.

## 3. Questions and Objectives

| Research question | Observable test |
|---|---|
| Does explicit context improve behavior prediction? | Accuracy and macro recall against majority and previous-tool baselines |
| Does longer action history help? | DAG versus bigram, with state-only retained as a strong control |
| Does joint conditioning improve over output-level combination? | Joint versus fixed cascade, overall and on disagreements |
| Are confidence scores useful? | NLL, Brier, calibration bins, confidence-coverage curves |
| Do traces contain repeatable fragments? | Training support, held-out exact matches, covered steps and compression |
| Does prediction improvement translate to workflow value? | Separate window and dictionary metrics, including negative deltas |

Accuracy and recall remain core objectives throughout. No universal target such as “accuracy above 95%” is imposed: difficulty depends on data construction and available information. Rare-tool recall and support are reported rather than hidden by the average.

## 4. Functional Scope

The initial requirements remain supported: event loading, state abstraction, four baselines, classification and probability metrics, confidence gates, cost proxies, visualizations, generated reports, and tests. Extensions retain these capabilities and add:

- Bounded action-history graph prediction and longest-suffix backoff.
- Supported subworkflow discovery, forward proposal replay, and trace compression.
- Joint counts, sparse-context interpolation, entropy/support diagnostics, and fusion-versus-cascade comparison.

The current stability outputs are confidence and entropy, not an independently validated stability classifier. Subworkflow candidates are repeated contiguous sequences, not arbitrary branching executable programs.

## 5. Constraints and Non-Goals

The code is CPU-friendly and uses NumPy, NetworkX, and Matplotlib rather than a neural framework. Explicit counts make the results inspectable. Event interfaces allow another data source without replacing the model interface.

The default data are generated from four hand-authored templates. Phase is a strong predictor by construction. Costs and latencies are sampled, not measured. Tool arguments, permissions, semantic equivalence of alternative solutions, and final task success are not modeled.

No environment transition kernel, reinforcement-learning policy, causal graph discovery, concurrency induction, or production execution controller is implemented. Neural models and public benchmark adapters remain [specified future work](08_future_work.md).

## 6. What Would Count as Progress?

For this prototype, progress means a reproducible comparison with clear failure cases, not a forced positive result. The evidence already separates a modest prediction benefit from no additional compression benefit.

A stronger next study would show greater executable reuse **at the same failure-risk and task-success constraints**, on task-held-out data, with actual planning costs. That claim requires new data and evaluation; it does not follow from the current tables.
