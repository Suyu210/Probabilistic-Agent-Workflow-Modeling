# Research Development

This account records how the technical question changed. It is a reconstruction from the implemented models, requirements, and results, not a claim that every later mathematical interpretation guided the original implementation.

## 1. Narrowing a Broad Automation Goal

The initial motivation was repeated agent planning. Building a complete orchestrator would mix representation, planning, tool execution, and memory. The first tractable question instead became: can event histories be mapped to interpretable states that predict normalized next actions?

That choice made the target observable and allowed a complete offline experiment. It also limited the conclusion to behavior prediction.

## 2. Making Recall a Core Objective

Global accuracy can reward frequent tools while ignoring verification or recovery actions. Accuracy was therefore paired with macro recall, class-level support and recall, and top-k accuracy. Probability losses and confidence gates were added because a top-action label alone cannot justify a decision to stop replanning.

The four original baselines tested progressively richer context. State-only was already strong on the template-generated data. This was evidence to preserve it as a serious control, not merely a preliminary model to discard.

## 3. Adding Workflow Order

A state-action table does not explicitly represent a repeated multi-step fragment. The bounded-prefix DAG added an order-based view, with longest-suffix backoff and inspectable expansion edges.

In the first five-model comparison, DAG accuracy was 86.77%, above bigram's 74.90% but below state-only's 95.91%. This supported keeping sequential context while rejecting the expectation that a graph representation must improve next-action prediction.

The graph's role expanded into supported fragment discovery and compression. This introduced a second target: not just classifying actions, but representing repeated sequences in fewer units.

## 4. Testing Joint Conditioning Against a Cascade

The next question was whether state and prefix should be combined before or after probability estimation. The implementation added joint counts and compared them with a transparent fixed-rule cascade.

The joint model improved accuracy and macro recall over that cascade. On the state-DAG disagreement subset, it made 10 additional correct predictions. Yet its overall improvement over state-only was just 2 correct predictions, and state-only had better NLL and Brier.

This changed the interpretation from “one model should dominate” to “different metrics reveal different strengths.” The fixed cascade is not the strongest conceivable combination, and the comparison remains single-seed and synthetic.

## 5. The Important Negative Result

Joint modeling did not increase dictionary compression and reduced the best retrospective-window net-step proxy from 311 to 299. The negative finding was retained.

Subsequent inspection clarified that the window evaluator selects fragments using their observed future states and actions. Its reported perfect precision is built into the selection rule. This makes it useful for diagnosing structure in logs but unsuitable for proving online reliability.

Two questions now need separation: is the joint distribution well estimated, and is next-action prediction the right learning target for workflow reuse? The first leads to the information-versus-estimation decomposition; the second leads to [decision sufficiency](06_decision_sufficiency.md).

## 6. What Was Added Later as Mathematical Interpretation

The partition view of state abstraction, XOR example, NLL decomposition, and fixed-macro regret argument explain the observed modeling choices and motivate future experiments. They apply standard probability, information theory, and decision theory. They are not new convergence guarantees for the existing code.

The neural proposal is likewise a plan, not a completed experiment. It is most useful if it tests target-aligned representation learning, rather than merely replacing a transparent estimator with a larger one.

## 7. The Research Loop

| Need | Model or test | Observation | Revised question |
|---|---|---|---|
| Reduce repeated planning | State-conditioned counts | Strong next-action prediction on templates | Where does action order add information? |
| Capture workflow order | Bounded-prefix DAG | Better than bigram, worse than state-only | Can order support fragment discovery? |
| Reuse fragments | Replay and compression | Repeated paths and threshold trade-offs | Does current state affect applicability? |
| Combine state and order | Joint counts versus cascade | Better prediction, no extra compression | Is the target sufficient for execution decisions? |
| Learn a better shared representation | Small-model specification | No implementation evidence yet | Which independent outcome labels and risk constraints are needed? |

The reusable methodological lesson is to define a target, build a strong comparison, inspect what the metric actually measures, and revise the question when the evidence does not support the original expectation.
