# Research Design

## ARS Routing Note

This project is executed through the local `academic-research-suite` workflow. The relevant phases are:

1. Deep research scoping: define the research question and literature grounding.
2. Experiment design/execution: implement and validate a reproducible code experiment.
3. Report compilation: document research background, mathematical mapping, architecture, results, and limitations.

The user requested continuous execution, so non-critical ARS checkpoints are treated as auto-continue. Integrity-sensitive claims are still marked with evidence and limitations.

## Topic Area

AI agents increasingly solve tasks through multi-step workflows that combine LLM calls, retrieval, tool/API calls, code execution, memory updates, and verification. These workflows create event traces. The project treats those traces as structured behavioral data and asks whether simple probability models can identify reusable decision states.

## Primary Research Question

Can interpretable state-transition probability models learned from AI agent tool-call trajectories predict next-tool actions with useful accuracy and recall, and identify high-confidence states where workflow reuse can reduce replanning cost?

## FINER Assessment

| Criterion | Score | Justification |
|---|---:|---|
| Feasible | 5/5 | The first version only needs offline event logs and discrete probability estimation. A synthetic sample is included; public traces can be added later. |
| Interesting | 4/5 | The problem connects agent workflow memory, process mining, tool-use benchmarks, and cost-sensitive orchestration. |
| Novel | 3/5 | Markov models are classical, but applying an interpretable state abstraction plus recall-aware reuse analysis to agent tool traces is a useful undergraduate-level research contribution. |
| Ethical | 4/5 | Offline traces can be anonymized. The main ethical risk is logging sensitive tool inputs; the project therefore models normalized tool events rather than private payloads. |
| Relevant | 5/5 | Agents are increasingly costly, tool-heavy systems. A measurable reuse gate could reduce unnecessary replanning. |
| **Average** | **4.2/5** | Suitable for a small research project with clear quantitative outputs. |

## Scope Boundaries

**In scope**

- Offline tool-call trajectory modeling.
- Discrete state abstraction.
- Next-tool prediction.
- Accuracy and recall as core metrics.
- Confidence calibration and confidence-gated reuse.
- Estimated token/planner-call savings.
- Visualization and reproducible tests.

**Out of scope for stage 1**

- Production agent orchestration.
- Prompt/memory management systems.
- Full DAG workflow induction.
- SOTA neural sequence modeling.
- Online deployment decisions that affect real users.

## Sub-Questions

1. Do tool-using agent trajectories show stable state-to-action transition patterns beyond a global majority baseline?
2. Does the interpretable state model improve both accuracy and macro recall over weaker baselines?
3. Which tool classes have low recall, and what does that reveal about state abstraction quality?
4. At different confidence thresholds, how much workflow reuse is possible before recall drops too much?
5. Which high-confidence transitions are plausible candidates for stage-2 DAG subworkflow extraction?

## Methodology Blueprint

### Research Paradigm

**Selected**: Positivist / quantitative modeling.

The research question asks for measurable prediction quality and cost trade-offs. It fits supervised sequence prediction and probabilistic evaluation.

### Method

**Type**: Quantitative offline experiment.

**Specific method**: Train/test evaluation of count-based Markov-style models on event-log trajectories.

### Data Strategy

The repository includes a deterministic synthetic trajectory generator to keep the project runnable. For the research report, this is a smoke-test dataset, not the final empirical evidence. Real-data adapters should later target:

- AppWorld traces for multi-app API tasks.
- BFCL traces for function/tool-calling cases.
- ToolBench-style tool-use sequences for broader tool diversity.

### Analytical Framework

1. Normalize event logs into `Event` records.
2. Abstract each event into a discrete `State`.
3. Create supervised examples `(s_t, a_t)`.
4. Split by trajectory, not by row, to avoid leakage.
5. Train baselines and Markov-style count models.
6. Evaluate accuracy, macro recall, per-tool recall, top-k accuracy, NLL, Brier score.
7. Run confidence-gated reuse simulation.
8. Visualize transition structure and recall/cost trade-offs.

### Validity Criteria

| Criterion | Strategy |
|---|---|
| Internal validity | Train/test split is by trace; tests cover state construction and metrics. |
| Construct validity | State fields are interpretable and directly tied to workflow planning concepts. |
| External validity | Synthetic results are labeled as preliminary; public benchmark traces are listed as next empirical step. |
| Reliability | Synthetic data is deterministic by seed; command-line run regenerates artifacts. |
| Metric validity | Accuracy is paired with macro/per-tool recall so frequent tools do not hide minority-tool failure. |

### Limitations by Design

- Count models cannot learn semantic similarity between states.
- Synthetic traces can overstate predictability.
- Macro recall is sensitive to rare classes; support counts are reported.
- Cost savings are estimates, not production measurements.

## Core Success Criteria

The stage-1 project is successful if it produces:

1. A cleaned trajectory-to-example dataset.
2. A documented state abstraction.
3. Baseline and state-transition models.
4. A metrics table where accuracy and recall are visible first-class outcomes.
5. Per-tool recall diagnostics.
6. A confidence threshold curve showing reuse coverage, recall retained, and estimated savings.
7. Four or more visualizations.
8. A reproducible test suite.

