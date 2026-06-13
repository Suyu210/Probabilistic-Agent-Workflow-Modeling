# Incremental E2E Report: Unified Probabilistic Workflow Graph

## Requirement

Implement a unified probabilistic graph model that jointly supports next-action prediction, stability judgement, workflow reuse, process compression, and subworkflow discovery. The comparison target is a two-stage cascade that first predicts from state and then uses DAG workflow evidence with a hand-written conflict rule.

All previous baselines remain unchanged. The new models are appended after `dag_workflow_graph`: `cascade_state_dag` and `state_conditioned_workflow_graph`.

## Problem-Domain Intuition

A state model asks: under the current task phase, previous tool, evidence flag, error flag, and budget bucket, what should the next action be? A DAG workflow model asks: given the recent action prefix, what action usually comes next? A cascade keeps these as two separate experts and then resolves disagreement after the fact.

The unified model treats state and workflow prefix as two coordinates of the same decision space. It estimates the action distribution inside a joint context and only backs off to state-only or prefix-only evidence when that joint context is sparse. This is the first-principles difference: the cascade fuses decisions; the unified graph fuses sufficient statistics before the decision.

## Mathematical Mapping

Let `S_t` be the discrete agent state, `P_t = (A_{t-k}, ..., A_{t-1})` be the bounded workflow prefix, and `A_t` be the next action. The cascade computes two marginal predictors and combines outputs:

```text
q_cascade(a | S_t, P_t) = g(q_S(a | S_t), q_P(a | P_t))
```

The unified model estimates the joint conditional distribution with Bayesian smoothing and backoff:

```text
q_unified(a | S_t, P_t) = lambda_joint q(a | S_t, P_t)
                         + lambda_S q(a | S_t)
                         + lambda_P q(a | P_t)
                         + lambda_0 q(a)
```

The model's unique value should appear when the conditional interaction term is nonzero:

```text
I(A; P | S) = H(A | S) - H(A | S, P)
I(A; S | P) = H(A | P) - H(A | S, P)
```

If both terms are close to zero, state and prefix are mostly redundant, so the unified method has little theoretical room to beat a cascade. If either term is positive, the joint space contains information that a post-hoc cascade can lose.

## Prediction Metrics

| Model | Accuracy | Macro Recall | Top-k Accuracy | NLL | Brier | Mean Confidence |
|---|---:|---:|---:|---:|---:|---:|
| majority | 0.163 | 0.053 | 0.368 | 2.771 | 0.923 | 0.154 |
| bigram_previous_tool | 0.749 | 0.703 | 0.907 | 0.878 | 0.349 | 0.584 |
| state_markov | 0.959 | 0.969 | 0.979 | 0.417 | 0.124 | 0.735 |
| second_order_state | 0.957 | 0.969 | 0.977 | 0.474 | 0.148 | 0.710 |
| dag_workflow_graph | 0.868 | 0.927 | 0.967 | 0.797 | 0.302 | 0.633 |
| cascade_state_dag | 0.944 | 0.955 | 0.986 | 0.531 | 0.175 | 0.681 |
| state_conditioned_workflow_graph | 0.963 | 0.976 | 0.988 | 0.481 | 0.151 | 0.688 |

## Information-Gain Evidence

| H(A|S) | H(A|P) | H(A|S,P) | I(A;P|S) | I(A;S|P) |
|---:|---:|---:|---:|---:|
| 0.024 | 0.220 | 0.016 | 0.008 | 0.204 |

Interpretation: `H(A|S,P)` is the residual uncertainty after seeing both state and workflow prefix. The two conditional information values estimate how much one coordinate still contributes after the other is already known.

## Fusion vs Cascade Quantitative Value

| Delta Accuracy | Delta Macro Recall | Delta NLL | Delta Brier | Conflict Gain | Delta Correct Step Recall | Delta Compression Gain | Delta Utility |
|---:|---:|---:|---:|---:|---:|---:|---:|
| +0.019 | +0.021 | +0.050 | +0.024 | +0.137 | -0.031 | +0.000 | -12.000 |

`Delta NLL` and `Delta Brier` are defined as cascade loss minus fusion loss, so positive means the unified model is better calibrated. `Delta Utility` is the difference in best net saved workflow steps.

## Disagreement Stress Test

| Conflict Examples | Conflict Rate | Cascade Conflict Accuracy | Fusion Conflict Accuracy | Conflict Gain |
|---:|---:|---:|---:|---:|
| 73 | 0.142 | 0.603 | 0.740 | +0.137 |

The disagreement subset is important because it isolates the cases where state and DAG evidence do not vote for the same action. That is where a unified decision space should have the clearest advantage over a rule-based cascade.

## Workflow Reuse and Compression

| Method | Best Threshold | Reuse Precision | Correct Step Recall | Compression Gain | Net Saved Steps | Dictionary Compression Gain | Covered Step Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cascade | 0.40 | 1.000 | 0.860 | 0.605 | 311 | 0.646 | 0.909 |
| Unified | 0.40 | 1.000 | 0.829 | 0.582 | 299 | 0.646 | 0.909 |

## Top Unified Subworkflows

| Task | Sequence | Length | Occurrences | Trace Support | Min Step Prob. | Success Rate | Value |
|---|---|---:|---:|---:|---:|---:|---:|
| data_analysis | planner -> load_data -> clean_data -> fit_model | 4 | 39 | 39 | 0.725 | 0.923 | 78.319 |
| data_analysis | load_data -> clean_data -> fit_model -> evaluate_model | 4 | 37 | 37 | 0.776 | 0.919 | 77.001 |
| data_analysis | clean_data -> fit_model -> evaluate_model -> plot_results | 4 | 37 | 37 | 0.774 | 0.973 | 76.779 |
| coding | planner -> inspect_code -> edit_code -> run_tests | 4 | 40 | 40 | 0.724 | 0.850 | 72.031 |
| research | search -> browse -> extract -> verify | 4 | 31 | 31 | 0.754 | 0.968 | 65.666 |
| research | browse -> extract -> verify -> synthesize | 4 | 30 | 30 | 0.754 | 0.967 | 65.593 |
| customer_service | planner -> lookup_account -> search_catalog -> update_record | 4 | 40 | 40 | 0.724 | 0.775 | 64.009 |
| research | planner -> search -> browse -> extract | 4 | 33 | 33 | 0.724 | 0.909 | 63.169 |
| research | extract -> verify -> synthesize -> final | 4 | 38 | 38 | 0.754 | 0.947 | 62.141 |
| data_analysis | fit_model -> evaluate_model -> plot_results -> final | 4 | 31 | 31 | 0.749 | 0.935 | 60.952 |

## Conclusion

On this E2E run, the claim that unified state-prefix modelling improves the fusion-vs-cascade value is `not supported on this run` by the best-step-utility metric.
Prediction delta: accuracy `+0.019`, macro recall `+0.021`. Workflow delta: correct step recall `-0.031`, compression gain `+0.000`, utility `-12.000`.

A negative or small delta is still scientifically useful: it says the current synthetic traces do not yet provide enough state-prefix interaction, or the smoothing/backoff weights should be learned rather than fixed. A positive delta supports the hypothesis that one unified probabilistic space can reduce conflict-handling loss compared with a two-stage cascade.

## New Artifacts

- `outputs/tables/fusion_vs_cascade_value.csv`
- `outputs/tables/unified_information_gain.csv`
- `outputs/tables/unified_context_stability.csv`
- `outputs/tables/cascade_workflow_reuse.csv`
- `outputs/tables/fusion_workflow_reuse.csv`
- `outputs/tables/cascade_subworkflows.csv`
- `outputs/tables/fusion_subworkflows.csv`
- `outputs/tables/cascade_compression_summary.csv`
- `outputs/tables/fusion_compression_summary.csv`
- `outputs/figures/fusion_vs_cascade_value.png`
- `outputs/figures/unified_information_gain.png`
- `outputs/figures/fusion_cascade_reuse_comparison.png`
- `outputs/figures/unified_context_stability.png`
- `outputs/increments/unified_probabilistic_workflow_graph_report.md`
