# Problem: Repeated Decisions in Tool-Using Agents

## 1. When Is a Familiar Sequence Enough?

A coding trace may contain `inspect_code → edit_code → run_tests`. After successful tests, the agent may finish; after a failure, it may inspect the code again. The tool sequence is the same, but the execution state changes what should follow.

Repeated sequences suggest a way to reduce planning effort: recognize a familiar situation and reuse several decisions together. That requires answering two different questions:

1. **Behavior prediction:** given the information available before an action, what normalized tool type will the logged agent choose?
2. **Workflow reuse:** can a sequence serve as one planning unit while retaining the information needed for successful execution?

Ordinary traces provide labels for the first question. The second needs workflow outcomes, failure costs, and an environment in which a proposed sequence can run. PAWM estimates next-action probabilities and measures offline reuse proxies; connecting the two is the main unresolved problem.

## 2. What Each Representation Leaves Out

An action-frequency baseline ignores context. A previous-tool model captures local order but loses task phase and execution outcome. A hand-built state can retain those signals while discarding longer sequential context. A workflow-prefix model keeps order but can merge situations with different evidence, errors, or permissions.

Joint conditioning can retain interactions that disappear when two separately estimated predictions are combined. It also divides the observations among more contexts, leaving fewer examples per estimate. The comparison therefore depends on both the information retained and the error introduced by fitting sparse counts.

Even a good next-action representation can omit information needed to decide whether a whole fragment will succeed. The [decision-sufficiency analysis](06_decision_sufficiency.md) examines that mismatch. Workflow memory, joint conditional modeling, and temporal abstraction have established research histories; [related work](07_related_work.md) connects those ideas to this experiment.

## 3. Research Questions

| Question | Measurement |
|---|---|
| Does explicit state improve behavior prediction? | Accuracy and macro recall against majority and previous-tool baselines |
| Does longer action history help? | DAG versus bigram, with state-only as a control |
| Does joint conditioning improve over output-level combination? | Joint versus fixed cascade, overall and on disagreements |
| How useful are confidence scores? | NLL, Brier, calibration bins, confidence-coverage curves |
| Which fragments repeat? | Training support, held-out exact matches, covered steps, and compression |
| Does prediction improvement translate to workflow value? | Separate window and dictionary metrics, including negative deltas |

Accuracy is paired with macro and per-tool recall because frequent actions can hide failures on rarer verification and recovery steps. Numeric targets depend on the data and observable context; the synthetic experiment has no universal accuracy cutoff. Confidence gates are evaluated for coverage as well as precision: a rule that accepts almost nothing has little reuse value.

## 4. Implemented Scope

The pipeline loads events, constructs discrete states, fits four initial baselines, evaluates classification and probability metrics, scans confidence gates and assumed costs, and produces tables, figures, reports, and tests. Three extensions add:

- A bounded action-history graph with longest-suffix backoff.
- Supported subworkflow discovery, forward proposal replay, and trace compression.
- Joint state-prefix counts, sparse-context interpolation, entropy/support diagnostics, and comparison with a fixed cascade.

Here, stability means concentration of an estimated action distribution, measured by confidence and entropy. It has no independent success label. Subworkflow candidates are repeated contiguous sequences; their applicability as branching or executable programs has not been established.

## 5. Data and Computational Constraints

The default corpus comes from four hand-authored templates. Phase is highly predictive by construction, while costs and latencies are sampled. Tool arguments, permissions, semantic equivalence between alternative solutions, and final task success are absent. A real-data adapter will also need to establish which state fields are observable before each action.

Explicit counts keep the models inspectable and suitable for a small CPU experiment. NumPy, NetworkX, and Matplotlib support the pipeline without a neural framework. A common event schema allows additional data sources to enter through the existing model interface.

The initial resource-saving goal also included latency, storage, caching, and transfer between tasks. Those directions require execution and resource measurements beyond the current offline pipeline. The [remaining experiments](08_future_work.md) distinguish these longer-term questions from the implemented analysis and the specified small-model study.

## 6. The Test That Still Matters

In the reference run, the joint model makes two more correct predictions than state-only and ten more than the cascade. It produces no additional dictionary compression and a lower retrospective-window saved-unit proxy. This separates the prediction question from the reuse question in a concrete way.

A stronger result would be greater executable reuse at the same failure risk and task-success tolerance, on held-out tasks and with measured planning costs. Establishing that result requires new outcome data rather than another interpretation of the current accuracy table.
