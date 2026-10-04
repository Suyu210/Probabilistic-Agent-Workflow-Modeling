# From Next-Tool Prediction to Workflow Value

## 1. Starting with an Observable Decision

The initial motivation was the cost of repeated agent planning: could a familiar stretch of tool use be recalled as a workflow? A complete execution system would involve planning, tool arguments, memory, and recovery. The first experiment focused on the part already visible in event logs: predicting the next normalized tool from the available history.

The state representation retained task type, phase, previous tool, previous error, evidence, and budget. Four baselines tested how much this context added beyond action frequency and the previous tool alone. Macro and per-tool recall accompanied accuracy so that a model could not hide missed verification or recovery actions behind frequent labels. Probability losses and confidence gates then tested what the predicted distributions added beyond their top label.

## 2. State Was Already a Strong Control

On the reference synthetic split, state-only predicts 493 of 514 held-out steps correctly. Adding the previous state gives 492. The more detailed representation does not improve the result.

This is a useful constraint on subsequent models. The templates already make task phase highly informative, so a new model has little room to improve the top-action prediction. State-only remains a central comparison throughout the workflow and joint-model extensions.

## 3. What the Prefix Graph Added

The bounded-prefix DAG represents recent action order explicitly. It predicts 446 steps correctly, compared with the bigram's 385 and state-only's 493: accuracies of 86.77%, 74.90%, and 95.91%, respectively.

The graph is more useful for exposing repeated sequences than for replacing the state predictor. For example, `clean_data → fit_model → evaluate_model → plot_results` occurs 37 times in 37 training traces. That fragment gives the workflow study a concrete object: a sequence whose support, continuation probabilities, logged matches, and representation savings can all be measured.

Forward proposal replay also exposes a coverage trade-off. At a minimum step probability of 0.70, 101 of 135 DAG proposals match the logged continuation exactly. At 0.80, 33 of 35 match, but they correctly cover only 66 of the 514 test steps. A higher match rate alone would miss this loss of coverage. The [results](../reports/README.md) retain the complete threshold scan.

## 4. Ten Steps Against the Cascade, Two Against State-Only

The joint model estimates next-action probabilities from state and prefix together, with smoothing and support-based backoff. The fixed cascade estimates them separately and combines the output distributions using explicit rules.

State-only and DAG disagree on 73 held-out examples. On those examples, the cascade gets 44 right and the joint model gets 54 right. Overall, joint reaches 495 correct predictions against the cascade's 485. Yet it is only two predictions ahead of state-only, which also has better NLL and Brier scores.

The fitted models therefore rank differently under classification and probability loss. The joint model helps against the implemented cascade; this comparison does not settle how it would fare against tuned mixing rules, a different seed, or a different task distribution.

## 5. Better Prediction Did Not Buy More Compression

Joint and cascade dictionaries each compress the 514 test steps to 182 representation units, covering the same 467 steps. The retrospective-window comparison favors the cascade: its best saved-unit proxy is 311, against 299 for joint. Prediction gains did not carry through to these workflow measurements.

There is also a limitation in what the window measurement can test. It accepts a fragment only after inspecting its observed future states and actions. Accepted windows consequently have precision one by construction. That is useful for locating supported structure in a log, but an execution system cannot inspect the future in this way.

The open question becomes more specific: which information and labels are needed to decide whether to execute a fragment, rather than merely predict its next tool?

## 6. Interpreting the Gap

The later mathematical analysis separates two possible sources of the gap. First, retaining more information also creates sparser contexts; information gain can be outweighed by estimation error. Second, next-action prediction and workflow execution have different targets. A representation can preserve everything needed for one and still lose something essential for the other.

The partition view, XOR example, and NLL decomposition in the [formulation](02_formulation.md) describe the first issue. The fixed-macro argument in [decision sufficiency](06_decision_sufficiency.md) describes the second. These applications of standard probability, information theory, and decision theory interpret the completed experiment; they are separate from the count-model implementation and do not provide a convergence guarantee for it.

The [small-model proposal](08_future_work.md) follows from this distinction. Its shared representation would be trained on action, stability, boundary, and value targets. Independent execution outcomes are needed to establish whether those additional targets improve reuse. Reproducing graph-derived labels alone would leave the central question unanswered.
