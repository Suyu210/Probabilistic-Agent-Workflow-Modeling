# Future Work: Outcome-Aware Shared Representations

**Status: requirements and design only.** The current repository contains no neural encoder, training routine, benchmark adapter, or risk-controlled executor. All existing baselines remain necessary controls.

## 1. The New Requirement

Test whether a small shared representation of a trace prefix can support next-action prediction, stability assessment, segment boundaries, and reuse value. Its value is not model size itself, but whether sharing information improves the decision targets under a fixed data and compute budget.

To predict $A_t$, use only previous events and pre-action context:

$$
z_t=f_\theta(e_{<t},\text{observable context}_t).
$$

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
| Reports and figures | Prediction, conflict, risk-coverage, utility, and negative results |

Additional dependencies should be optional; a minimal PyTorch implementation is a candidate. No existing model, default behavior, or artifact should be removed.

## 3. Data and Label Requirements

The current 1,713 synthetic events suffice for interface checks, not a neural generalization claim. Obtain benchmark traces by executing tasks, logging API calls and feedback, mapping to the event schema, and separately recording final task success and macro outcomes.

AppWorld is the first planned environment; BFCL, ToolBench, WebLINX, and WorkArena are possible later comparisons subject to schema and license review. No adapter is currently present. Do not infer access, compatibility, or evaluation equivalence merely from a dataset name.

Use task/trace-level train/dev/test splits. Learn vocabularies and dictionaries on training data or from an explicitly known catalog; tune hyperparameters, thresholds, and weights on dev; reserve test for fixed-model evaluation.

Teacher labels can initialize a prototype:

$$
y_{\rm stable}=\mathbf1[H(q_{\rm graph})\leq h_0,\ \operatorname{support}\geq k].
$$

Boundaries may come from mined fragments and value from saved-unit proxies. These are weak labels. Matching a teacher does not independently validate safety; successful execution labels are required for the stronger outcome-aligned claim.

## 4. Model and Data Budgets

| Exploratory budget | Indicative step count | Purpose |
|---|---:|---|
| 0.1M-1M parameters | 10,000-50,000 | Small action-prediction feasibility study |
| 1M-5M parameters | 50,000-200,000 | Shared multi-task representation |
| Larger pretrained model with adapters | Not established | Only if language/API semantics require it |

The previously proposed first prototype range is approximately **0.5M-5M parameters**. These counts are design estimates, not sample-complexity results or verified hardware requirements. Large-language-model fine-tuning is not part of the next minimal study.

Possible objective:

$$
\mathcal L=\lambda_a\operatorname{CE}(A)
+\lambda_s\operatorname{BCE}(Y_{\rm stable})
+\lambda_b\operatorname{BCE}(Y_{\rm boundary})
+\lambda_v\operatorname{MSE}(V).
$$

For reliable reuse, replace or supplement teacher stability with independent workflow outcomes. Multi-task learning can cause negative transfer; an action-only encoder and outcome-aware encoder with matched budgets are required controls.

## 5. Dependency-Ordered Experiments

1. Audit pre-action observability and build a tiny executable benchmark export.
2. Establish train/dev/test splits, strong state-only and tuned-cascade controls, and trace-level uncertainty estimates.
3. Add deterministic sequence encoding and an optional action-only encoder.
4. Add stability, boundary, and value heads with provenance for every label.
5. Compare executable reuse at fixed failure risk and task-success tolerance.

Completion requires preserved baseline behavior, reproducible training, converted prediction outputs, a functioning external-data adapter, and reports that distinguish synthetic, teacher-label, and execution evidence. Outperforming the baseline is a hypothesis, not a condition for reporting the experiment.

## 6. Quantifying Benefits Not Yet Established

Continue reporting accuracy, macro/per-tool recall, NLL, Brier, and disagreement accuracy. For workflow value, measure risk versus coverage, task success, actual planner calls, actual tokens/latency, and API calls still executed inside macros.

Discovery F1 requires independent fragment labels or equivalence rules. Depth/breadth/dispersion should be conditioned on task difficulty and success, as discussed in [Evaluation](04_evaluation.md).

Claims about simpler tuning or shorter iteration time require recorded numbers of validation runs, manual rules, hyperparameters, and wall-clock effort to reach the same target. Adding these heterogeneous counts into one score requires explicit weights; no such benefit has been measured.

If a neural model improves classification but not execution utility, report that separation. If count models remain better at this data scale, retain them. A compact representation is valuable only when it preserves the information needed for the chosen decision.
