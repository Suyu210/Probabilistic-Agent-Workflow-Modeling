# Results and Discussion

## Experiment Conditions

Reference: `synthetic-240-seed13`, locally reproduced on 2026-10-04. Four hand-authored task templates, 240 trajectories, 1,713 events, 19 actions; 168/72 train/test traces and 1,199/514 train/test steps. [Protocol](../docs/04_evaluation.md) and [commands](../experiments/README.md) explain the assumptions.

The reference contains all 22 CSV outputs, the all-model prediction JSON, and 13 figures. The [reproduction check](../experiments/README.md) compares a fresh run with these files. Results below concern this single seed and these four synthetic task families.

## 1. Prediction

| Model | Correct / 514 | Accuracy | Macro recall | Top-3 | NLL | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Majority | 84 | 0.1634 | 0.0526 | 0.3677 | 2.7708 | 0.9229 |
| Previous-tool bigram | 385 | 0.7490 | 0.7031 | 0.9066 | 0.8782 | 0.3489 |
| State-only | 493 | 0.9591 | 0.9692 | 0.9786 | **0.4167** | **0.1236** |
| Second-order state | 492 | 0.9572 | 0.9686 | 0.9767 | 0.4738 | 0.1477 |
| Prefix DAG | 446 | 0.8677 | 0.9267 | 0.9669 | 0.7967 | 0.3023 |
| Fixed cascade | 485 | 0.9436 | 0.9550 | 0.9864 | 0.5308 | 0.1748 |
| Joint state-prefix | **495** | **0.9630** | **0.9762** | **0.9883** | 0.4805 | 0.1508 |

Source: [metrics.csv](tables/metrics.csv). Joint minus cascade: +1.95 percentage points accuracy, +2.12 points macro recall; probability-loss reductions 0.05027 NLL and 0.02401 Brier. Against state-only, joint adds only two correct examples and has **worse probability losses**.

This supports a limited prediction benefit over the implemented cascade. It does not establish a significant generalization gain or that all probability-quality criteria improve.

### Where the Joint Model Misses

Of the joint model's 19 mistakes, 10 are missed `planner` actions. Planner recall is 74/84 (88.10%), the lowest of the 19 classes. The other misses are `final` and `run_tests` twice each, and `browse`, `evaluate_model`, `fit_model`, `plot_results`, and `verify` once each. All classes have at least 15 test examples; even a recall of 1 here is based on a small sample. See [per-tool recall](tables/per_tool_recall.csv) and [individual predictions](tables/predictions.csv).

Matching those predictions to the regenerated event log locates 13 mistakes immediately after an error, in the recovery phase; all 10 missed planner actions are among them. For example, at step 5 of `trace_0179_customer_service`, the previous `send_message` has failed. The logged action is `planner`, but the joint model predicts `verify` with confidence 0.326. The following `final` action is also missed. This is a concrete reason to inspect recovery contexts and their aftermath before adding more state fields. The synthetic recovery choices are randomized, so not every mismatch is necessarily resolvable from the available history.

## 2. Disagreement and Information

State-only and DAG disagree on 73 of 514 test examples (14.20%). Cascade is correct on 44, joint on 54: conflict accuracy 60.27% versus 73.97%, a 13.70-point difference. [Conflict table](tables/fusion_vs_cascade_conflicts.csv).

| Training plug-in quantity | Bits |
|---|---:|
| H(A given S) | 0.023709 |
| H(A given P) | 0.220065 |
| H(A given S,P) | 0.015725 |
| I(A;P given S) | 0.007984 |
| I(A;S given P) | 0.204340 |

Source: [information table](tables/unified_information_gain.csv), 1,199 training examples. State is highly informative in this construction. Prefix adds a small empirical increment after state. Sparse partition refinement biases this diagnostic; it is not a significance test or an independent proof that fusion is necessary.

![Training entropy and information](figures/unified_information_gain.png)

## 3. Forward DAG Proposals

| Minimum step probability | Proposals | Exact matches | Match precision | Correct step coverage | Compression gain | Net-step proxy |
|---:|---:|---:|---:|---:|---:|---:|
| 0.40 | 175 | 108 | 0.6171 | 0.6342 | 0.4241 | 151 |
| 0.70 | 135 | 101 | 0.7481 | 0.5700 | 0.3735 | 158 |
| 0.75 | 106 | 94 | 0.8868 | 0.4630 | 0.2802 | 132 |
| 0.80 | 35 | 33 | 0.9429 | 0.1284 | 0.0642 | 31 |
| 0.85-0.95 | 0 | 0 | Undefined | 0 | 0 | 0 |

Source: [all thresholds](tables/dag_workflow_reuse.csv). Values from 0.40 through 0.65 are identical because they accept the same proposal set. The largest scanned net-step proxy occurs at 0.70, under the assumed one-unit mismatch penalty; it is not a deployment-selected threshold.

![DAG replay trade-off](figures/dag_reuse_compression.png)

The x-axis is a threshold on the model's conditional probability at **every proposed step**. At 0.80, precision is high but only 66 of 514 steps are correctly covered. Above 0.80, there are no proposals, so precision is undefined and is left unplotted.

## 4. Retrospective Windows and Dictionary Compression

At window threshold 0.40:

| Model | Covered steps | Step coverage | Compressed units | Window gain | Saved-unit proxy |
|---|---:|---:|---:|---:|---:|
| Cascade | 442 | 0.8599 | 203 | 0.6051 | 311 |
| Joint | 426 | 0.8288 | 215 | 0.5817 | 299 |

Sources: [cascade windows](tables/cascade_workflow_reuse.csv), [joint windows](tables/fusion_workflow_reuse.csv). Accepted windows use observed future states/actions, so their reported precision of 1 is by construction. Joint has lower coverage and lower window compression in this run.

Dictionary results:

| Dictionary | Candidates | Macro uses | Covered steps | Compressed units | Gain |
|---|---:|---:|---:|---:|---:|
| DAG | 50 | 139 | 460 / 514 | 193 | 0.6245 |
| Cascade | 50 | 135 | 467 / 514 | 182 | 0.6459 |
| Joint | 50 | 135 | 467 / 514 | 182 | 0.6459 |

Sources: [DAG](tables/dag_compression_summary.csv), [cascade](tables/cascade_compression_summary.csv), [joint](tables/fusion_compression_summary.csv). These are exact-match representation savings, not API calls avoided. Joint and cascade tie on dictionary compression.

The [combined delta table](tables/fusion_vs_cascade_value.csv) mixes separately named quantities: its compression delta is dictionary-based (0), while its utility delta uses the best window proxy (-12). Window gain itself falls by 0.02335.

## 5. Other Diagnostics

At single-step confidence threshold zero, the test-ranked joint model accepts every prediction and produces a **571,200-token proxy**, calculated as $514(1200)-19(2400)$. No actual tokens were saved.

Subworkflow tables retain support, path products, minimum probability, event-status success, synthetic costs, and heuristic values. A leading DAG candidate is `clean_data -> fit_model -> evaluate_model -> plot_results`, with 37 occurrences in 37 training traces. Neither repetition nor a high heuristic score is independently verified macro applicability.

## 6. Complete Artifact Index

The tables contain the complete predictions, diagnostics, and workflow measurements for this run.

| Evidence | Tables |
|---|---|
| Seven-model comparison | [metrics](tables/metrics.csv), [all distributions](tables/predictions.json) |
| Test-ranked model diagnostics | [predictions](tables/predictions.csv), [per-tool recall](tables/per_tool_recall.csv), [confusion](tables/confusion_table.csv), [calibration bins](tables/calibration_bins.csv), [single-step thresholds](tables/threshold_curve.csv) |
| Prefix behavior | [edges](tables/dag_edges.csv), [matched depth](tables/dag_match_depth.csv), [DAG single-step thresholds](tables/dag_threshold_curve.csv) |
| DAG workflows | [candidates](tables/dag_subworkflows.csv), [replay](tables/dag_workflow_reuse.csv), [compression](tables/dag_compression_summary.csv) |
| Joint explanation | [information](tables/unified_information_gain.csv), [contexts](tables/unified_context_stability.csv), [conflicts](tables/fusion_vs_cascade_conflicts.csv), [deltas](tables/fusion_vs_cascade_value.csv) |
| Cascade workflows | [candidates](tables/cascade_subworkflows.csv), [windows](tables/cascade_workflow_reuse.csv), [compression](tables/cascade_compression_summary.csv) |
| Joint workflows | [candidates](tables/fusion_subworkflows.csv), [windows](tables/fusion_workflow_reuse.csv), [compression](tables/fusion_compression_summary.csv) |

| Figure | Reading note |
|---|---|
| [State-action heatmap](figures/state_action_heatmap.png) | Most frequent training states; shortened labels; not an environment transition matrix |
| [State-action network](figures/transition_network.png) | Top-state bipartite view; edge width is smoothed action probability |
| [Confidence bins](figures/confidence_accuracy.png) | Test-ranked model; annotations are bin counts |
| [Cost proxy](figures/cost_savings.png) | Assumed planning/error costs, not measured savings |
| [Per-tool recall](figures/per_tool_recall.png) | Test-ranked model, with test supports |
| [Prefix DAG](figures/dag_workflow_graph.png) | Frequent training expansion edges; raw count ratios |
| [DAG replay curve](figures/dag_reuse_compression.png) | Exact-match proposals, minimum step-probability threshold |
| [DAG candidates](figures/dag_subworkflow_discovery.png) | Training heuristic rank, not independent discovery ground truth |
| [Fusion deltas](figures/fusion_vs_cascade_value.png) | Loss improvements use cascade minus joint; coverage uses joint minus cascade |
| [Information](figures/unified_information_gain.png) | Training plug-in bits |
| [Window comparison](figures/fusion_cascade_reuse_comparison.png) | Retrospective coverage and representation compression |
| [Context scatter](figures/unified_context_stability.png) | Top 80 training contexts; support/confidence/entropy, not convergence |
| [Joint candidates](figures/unified_subworkflow_discovery.png) | Training sequence-level candidates scored in observed states |

The [reference manifest](reference_run.json) records the experiment settings and output files. The CLI also writes four Markdown reports under `outputs/`; their paths are listed in the [reproduction guide](../experiments/README.md).

## 7. Conclusion

On this construction, explicit state is a strong predictor; sequence context helps relative to bigram; joint conditioning improves on a particular output-level cascade. The main unresolved issue is the link from next-action prediction to executable workflow value.

The project has not shown greater online reliability, real cost savings, faster optimization convergence, or superiority on public benchmarks. The [next experiment](../docs/08_future_work.md) should add independently observed outcomes and a risk-constrained comparison before increasing model complexity.
