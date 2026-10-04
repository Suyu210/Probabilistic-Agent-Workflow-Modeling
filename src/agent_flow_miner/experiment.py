from __future__ import annotations

import json
from pathlib import Path

from .dag_model import DAGWorkflowModel
from .evaluation import (
    calibration_bins,
    conditional_information_rows,
    confusion_table,
    evaluate_model,
    conflict_gain_rows,
    metric_delta_rows,
    per_tool_recall_rows,
    prediction_json_rows,
    prediction_rows,
    split_by_trace,
    threshold_curve,
)
from .load_data import event_to_mapping, read_events, write_csv, write_jsonl
from .models import BigramActionModel, MajorityActionModel, SecondOrderStateModel, StateActionModel
from .sample_data import generate_synthetic_events
from .state_abstraction import build_examples
from .unified_model import CascadeStateDagModel, StateConditionedWorkflowGraphModel
from .visualization import (
    plot_dag_workflow_graph,
    plot_dag_reuse_compression,
    plot_context_stability_scatter,
    plot_confidence_accuracy,
    plot_cost_savings,
    plot_fusion_vs_cascade_deltas,
    plot_information_gain,
    plot_per_tool_recall,
    plot_state_action_heatmap,
    plot_subworkflow_candidates,
    plot_transition_network,
    plot_workflow_reuse_comparison,
)
from .workflow_mining import (
    SubworkflowCandidate,
    compress_with_subworkflows,
    dag_workflow_reuse_curve,
    mine_reusable_subworkflows,
    mine_probabilistic_subworkflows,
    model_workflow_reuse_curve,
)


def _write_json(path: str | Path, payload: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _example_rows(examples):
    rows = []
    for example in examples:
        rows.append(
            {
                "trace_id": example.trace_id,
                "step_index": example.step_index,
                "state": example.state.label(),
                "history": "START" if not example.history else " -> ".join(example.history),
                "action": example.action,
                "success": int(example.success),
                "cost_tokens": example.cost_tokens,
                "latency_ms": example.latency_ms,
            }
        )
    return rows


def _dag_edge_rows(model: DAGWorkflowModel) -> list[dict[str, str | int | float]]:
    rows = []
    for edge in model.dag_edges(min_count=2):
        rows.append(
            {
                "task_type": edge.task_type,
                "source": "TASK_PRIOR" if not edge.source else " -> ".join(edge.source),
                "action": edge.action,
                "target": " -> ".join(edge.target),
                "count": edge.count,
                "probability": edge.probability,
            }
        )
    return rows


def _dag_depth_rows(model: DAGWorkflowModel, examples) -> list[dict[str, str | int]]:
    rows = []
    for example in examples:
        rows.append(
            {
                "trace_id": example.trace_id,
                "step_index": example.step_index,
                "task_type": example.state.task_type,
                "history": "TASK_PRIOR" if not example.history else " -> ".join(example.history),
                "matched_depth": model.matched_depth(example),
                "truth": example.action,
            }
        )
    return rows


def _subworkflow_rows(candidates: list[SubworkflowCandidate]) -> list[dict[str, str | int | float]]:
    rows: list[dict[str, str | int | float]] = []
    for candidate in candidates:
        rows.append(
            {
                "task_type": candidate.task_type,
                "sequence": " -> ".join(candidate.sequence),
                "length": candidate.length,
                "occurrence_count": candidate.occurrence_count,
                "trace_support": candidate.trace_support,
                "path_probability": candidate.path_probability,
                "min_step_probability": candidate.min_step_probability,
                "success_rate": candidate.success_rate,
                "mean_tokens_per_occurrence": candidate.mean_tokens_per_occurrence,
                "saved_steps_per_use": candidate.saved_steps_per_use,
                "value_score": candidate.value_score,
            }
        )
    return rows


def _context_stability_rows(
    model: StateConditionedWorkflowGraphModel,
) -> list[dict[str, str | int | float]]:
    rows: list[dict[str, str | int | float]] = []
    for item in model.context_stability_rows(top_n=80):
        rows.append(
            {
                "state": "|".join(item.state),
                "task_type": item.task_type,
                "prefix": "TASK_PRIOR" if not item.prefix else " -> ".join(item.prefix),
                "support": item.support,
                "top_action": item.top_action,
                "confidence": item.confidence,
                "entropy": item.entropy,
            }
        )
    return rows


def _single_row(row: dict[str, float | int]) -> list[dict[str, float | int]]:
    return [row]


def _metric_by_model(metrics: list[dict[str, float | int | str]], model_name: str) -> dict[str, float | int | str]:
    return next(row for row in metrics if row["model"] == model_name)


def _best_reuse_row(rows: list[dict[str, float | int]]) -> dict[str, float | int]:
    return max(rows, key=lambda row: (float(row["net_saved_steps"]), float(row["reuse_precision"])))


def _write_dag_increment_report(
    path: Path,
    metrics: list[dict[str, float | int | str]],
    threshold_rows: list[dict[str, float | int]],
    dag_edges: list[dict[str, str | int | float]],
) -> None:
    dag = _metric_by_model(metrics, "dag_workflow_graph")
    state = _metric_by_model(metrics, "state_markov")
    bigram = _metric_by_model(metrics, "bigram_previous_tool")
    best_threshold = max(threshold_rows, key=lambda row: float(row["net_token_savings"]))
    accuracy_delta = float(dag["accuracy"]) - float(state["accuracy"])
    recall_delta = float(dag["macro_recall"]) - float(state["macro_recall"])
    top_edges = dag_edges[:10]

    lines = [
        "# DAG Workflow Graph: Prediction",
        "",
        "Offline exploratory results. Thresholds are scanned on the test set. "
        "Token savings use assumed costs, not executed planner calls.",
        "",
        "## Scope",
        "",
        "This is an incremental document. The existing baseline schemes remain unchanged: "
        "`majority`, `bigram_previous_tool`, `state_markov`, and `second_order_state` keep their original estimation logic. "
        "The new method is added as `dag_workflow_graph`.",
        "",
        "## Model Idea",
        "",
        "The DAG model mines bounded action-prefix subworkflows per task type. A node is an observed action history such as "
        "`planner -> search`; an edge appends one next action. Edges always increase prefix length in the visualization, "
        "so the workflow graph is acyclic. At prediction time, the model uses the longest matching suffix of the current "
        "trace history and backs off to shorter suffixes.",
        "",
        "## Comparison",
        "",
        "| Model | Accuracy | Macro Recall | Top-k Accuracy | NLL | Brier |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in metrics:
        lines.append(
            "| {model} | {accuracy:.3f} | {macro_recall:.3f} | {top_k_accuracy:.3f} | "
            "{negative_log_likelihood:.3f} | {brier_score:.3f} |".format(**row)
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- Compared with `state_markov`, DAG accuracy delta is `{accuracy_delta:+.3f}` and macro recall delta is `{recall_delta:+.3f}`.",
            f"- Compared with `bigram_previous_tool`, DAG improves accuracy from `{float(bigram['accuracy']):.3f}` to `{float(dag['accuracy']):.3f}` and macro recall from `{float(bigram['macro_recall']):.3f}` to `{float(dag['macro_recall']):.3f}`.",
            "- Fitted-model differences do not isolate information content from estimation error.",
            "- Sparsity, smoothing, and context quality are possible explanations requiring controlled ablations.",
            "",
            "## Confidence-Gated Reuse",
            "",
            f"The highest estimated net token saving occurs at threshold `{float(best_threshold['threshold']):.2f}` with "
            f"reuse coverage `{float(best_threshold['reuse_coverage']):.3f}`, gated accuracy `{float(best_threshold['gated_accuracy']):.3f}`, "
            f"correct reuse recall `{float(best_threshold['correct_reuse_recall']):.3f}`, and net token savings `{int(best_threshold['net_token_savings'])}`.",
            "",
            "## Top DAG Edges",
            "",
            "| Task | Source | Action | Target | Count | Probability |",
            "|---|---|---|---|---:|---:|",
        ]
    )
    for row in top_edges:
        lines.append(
            f"| {row['task_type']} | {row['source']} | {row['action']} | {row['target']} | {row['count']} | {float(row['probability']):.3f} |"
        )

    lines.extend(
        [
            "",
            "## New Artifacts",
            "",
            "- `outputs/figures/dag_workflow_graph.png`",
            "- `outputs/tables/dag_edges.csv`",
            "- `outputs/tables/dag_match_depth.csv`",
            "- `outputs/tables/dag_threshold_curve.csv`",
            "- `outputs/increments/dag_model_report.md`",
            "",
            "## Research Conclusion",
            "",
            "The DAG model is a useful second-stage candidate because it tests whether reusable workflow order exists in the action sequence itself. "
            "It should be kept as a comparison model beside the state-transition model, not as a replacement for the original baselines.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_dag_workflow_reuse_report(
    path: Path,
    candidates: list[SubworkflowCandidate],
    reuse_rows: list[dict[str, float | int]],
    compression_summary: dict[str, float | int],
) -> None:
    best_reuse = max(reuse_rows, key=lambda row: (float(row["net_saved_steps"]), float(row["reuse_precision"])))
    top_candidates = candidates[:10]
    lines = [
        "# DAG Workflow Fragments: Replay and Compression",
        "",
        "Forward proposals are compared with logged continuations, not executed. "
        "Zero-proposal precision is undefined; the compatibility table records zero. "
        "Compression counts representation units, not eliminated API calls.",
        "",
        "## New Requirement",
        "",
        "Use the DAG workflow graph model not only for next-action prediction, but also to implement three workflow-level abilities:",
        "",
        "1. Workflow reuse: propose a multi-step macro when DAG transition probabilities are stable.",
        "2. Process compression: replace repeated tool-call fragments with discovered macro units.",
        "3. Subworkflow discovery: list high-support, high-stability DAG paths as reusable workflow candidates.",
        "",
        "All existing baseline models remain unchanged. This increment adds a workflow-mining layer above `dag_workflow_graph`.",
        "",
        "## Mathematical Object",
        "",
        "For a trace prefix `p_t = (a_0, ..., a_{t-1})`, the DAG estimates:",
        "",
        "```text",
        "P(a_t | task_type, suffix_k(p_t))",
        "```",
        "",
        "A reusable subworkflow is a path:",
        "",
        "```text",
        "pi = (a_i, a_{i+1}, ..., a_j)",
        "```",
        "",
        "with support and minimum-step-probability filters. Path products and event-status success rates "
        "are diagnostics, not independently enforced safety thresholds. A matched fragment replaces "
        "its individual steps with one representation unit.",
        "",
        "## E2E Workflow-Reuse Result",
        "",
        "| Threshold | Proposals | Correct Reuses | Reuse Precision | Correct Step Recall | Compression Gain | Net Saved Steps |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in reuse_rows:
        lines.append(
            "| {threshold:.2f} | {proposals} | {correct_reuses} | {reuse_precision:.3f} | "
            "{correct_step_recall:.3f} | {compression_gain:.3f} | {net_saved_steps} |".format(**row)
        )

    lines.extend(
        [
            "",
            "## Best Operating Point",
            "",
            f"The best DAG reuse point by net saved steps is threshold `{float(best_reuse['threshold']):.2f}`: "
            f"reuse precision `{float(best_reuse['reuse_precision']):.3f}`, "
            f"correct step recall `{float(best_reuse['correct_step_recall']):.3f}`, "
            f"compression gain `{float(best_reuse['compression_gain']):.3f}`, "
            f"net saved steps `{int(best_reuse['net_saved_steps'])}`.",
            "",
            "## Dictionary Compression Summary",
            "",
            "| Candidate Count | Raw Steps | Compressed Units | Macro Uses | Covered Step Rate | Compression Ratio | Compression Gain |",
            "|---:|---:|---:|---:|---:|---:|---:|",
            "| {candidate_count} | {raw_steps} | {compressed_units} | {macro_uses} | {covered_step_rate:.3f} | {compression_ratio:.3f} | {compression_gain:.3f} |".format(
                **compression_summary
            ),
            "",
            "## Top Discovered Subworkflows",
            "",
            "| Task | Sequence | Length | Occurrences | Trace Support | Min Step Prob. | Success Rate | Value |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for candidate in top_candidates:
        lines.append(
            f"| {candidate.task_type} | {' -> '.join(candidate.sequence)} | {candidate.length} | "
            f"{candidate.occurrence_count} | {candidate.trace_support} | "
            f"{candidate.min_step_probability:.3f} | {candidate.success_rate:.3f} | {candidate.value_score:.3f} |"
        )

    lines.extend(
        [
            "",
            "## New Artifacts",
            "",
            "- `outputs/tables/dag_subworkflows.csv`",
            "- `outputs/tables/dag_workflow_reuse.csv`",
            "- `outputs/tables/dag_compression_summary.csv`",
            "- `outputs/figures/dag_reuse_compression.png`",
            "- `outputs/figures/dag_subworkflow_discovery.png`",
            "- `outputs/increments/dag_workflow_reuse_e2e_report.md`",
            "",
            "## Interpretation",
            "",
            "This increment changes the role of DAG from a next-action predictor to a workflow-structure miner. The best DAG paths are not just accurate one-step transitions; they are repeated, stable, compressible fragments that can become reusable workflow units.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_unified_increment_report(
    path: Path,
    metrics: list[dict[str, float | int | str]],
    information_rows: list[dict[str, float | int]],
    conflict_rows: list[dict[str, float | int]],
    value_rows: list[dict[str, float | int]],
    cascade_reuse_rows: list[dict[str, float | int]],
    fusion_reuse_rows: list[dict[str, float | int]],
    cascade_compression: dict[str, float | int],
    fusion_compression: dict[str, float | int],
    fusion_candidates: list[SubworkflowCandidate],
) -> None:
    cascade = _metric_by_model(metrics, "cascade_state_dag")
    fusion = _metric_by_model(metrics, "state_conditioned_workflow_graph")
    info = information_rows[0]
    conflict = conflict_rows[0]
    value = value_rows[0]
    best_cascade = _best_reuse_row(cascade_reuse_rows)
    best_fusion = _best_reuse_row(fusion_reuse_rows)

    lines = [
        "# Joint State-Prefix Model: Comparison",
        "",
        "The reuse windows below use observed future states and actions. Accepted-window precision "
        "is one by construction, not online reliability. Entropies are training plug-in estimates in bits. "
        "Model ranking and threshold selection on the same test split are exploratory.",
        "",
        "## Requirement",
        "",
        "Implement a unified probabilistic graph model that jointly supports next-action prediction, stability judgement, workflow reuse, process compression, and subworkflow discovery. The comparison target is a two-stage cascade that first predicts from state and then uses DAG workflow evidence with a hand-written conflict rule.",
        "",
        "All previous baselines remain unchanged. The new models are appended after `dag_workflow_graph`: `cascade_state_dag` and `state_conditioned_workflow_graph`.",
        "",
        "## Problem-Domain Intuition",
        "",
        "A state model asks: under the current task phase, previous tool, evidence flag, error flag, and budget bucket, what should the next action be? A DAG workflow model asks: given the recent action prefix, what action usually comes next? A cascade keeps these as two separate experts and then resolves disagreement after the fact.",
        "",
        "The unified model treats state and workflow prefix as two coordinates of the same decision space. It estimates the action distribution inside a joint context and only backs off to state-only or prefix-only evidence when that joint context is sparse. This is the first-principles difference: the cascade fuses decisions; the unified graph fuses sufficient statistics before the decision.",
        "",
        "## Mathematical Mapping",
        "",
        "Let `S_t` be the discrete agent state, `P_t = (A_{t-k}, ..., A_{t-1})` be the bounded workflow prefix, and `A_t` be the next action. The cascade computes two marginal predictors and combines outputs:",
        "",
        "```text",
        "q_cascade(a | S_t, P_t) = g(q_S(a | S_t), q_P(a | P_t))",
        "```",
        "",
        "The unified model estimates the joint conditional distribution with Bayesian smoothing and backoff:",
        "",
        "```text",
        "q_unified(a | S_t, P_t) = lambda_joint q(a | S_t, P_t)",
        "                         + lambda_S q(a | S_t)",
        "                         + lambda_P q(a | P_t)",
        "                         + lambda_0 q(a)",
        "```",
        "",
        "The model's unique value should appear when the conditional interaction term is nonzero:",
        "",
        "```text",
        "I(A; P | S) = H(A | S) - H(A | S, P)",
        "I(A; S | P) = H(A | P) - H(A | S, P)",
        "```",
        "",
        "Population conditional information motivates joint conditioning. Training plug-in estimates "
        "are affected by sparse context refinement and do not prove generalization or superiority over all cascades.",
        "",
        "## Prediction Metrics",
        "",
        "| Model | Accuracy | Macro Recall | Top-k Accuracy | NLL | Brier | Mean Confidence |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics:
        lines.append(
            "| {model} | {accuracy:.3f} | {macro_recall:.3f} | {top_k_accuracy:.3f} | "
            "{negative_log_likelihood:.3f} | {brier_score:.3f} | {mean_confidence:.3f} |".format(**row)
        )

    lines.extend(
        [
            "",
            "## Information-Gain Evidence",
            "",
            "| H(A given S) | H(A given P) | H(A given S,P) | I(A;P given S) | I(A;S given P) |",
            "|---:|---:|---:|---:|---:|",
            "| {h_action_given_state:.3f} | {h_action_given_prefix:.3f} | {h_action_given_state_prefix:.3f} | {i_action_prefix_given_state:.3f} | {i_action_state_given_prefix:.3f} |".format(
                **info
            ),
            "",
            "Interpretation: `H(A|S,P)` is the residual uncertainty after seeing both state and workflow prefix. The two conditional information values estimate how much one coordinate still contributes after the other is already known.",
            "",
            "## Fusion vs Cascade Quantitative Value",
            "",
            "| Delta Accuracy | Delta Macro Recall | Delta NLL | Delta Brier | Conflict Gain | Delta Correct Step Recall | Delta Compression Gain | Delta Utility |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
            "| {delta_accuracy:+.3f} | {delta_macro_recall:+.3f} | {delta_nll:+.3f} | {delta_brier:+.3f} | {conflict_gain:+.3f} | {delta_correct_step_recall:+.3f} | {delta_compression_gain:+.3f} | {delta_utility:+.3f} |".format(
                **value
            ),
            "",
            "`Delta NLL` and `Delta Brier` are cascade loss minus fusion loss: positive means better "
            "probability scores, not necessarily calibration alone. `Delta Compression Gain` is the "
            "dictionary difference; `Delta Utility` is the best retrospective-window net-step difference.",
            "",
            "## Disagreement Stress Test",
            "",
            "| Conflict Examples | Conflict Rate | Cascade Conflict Accuracy | Fusion Conflict Accuracy | Conflict Gain |",
            "|---:|---:|---:|---:|---:|",
            "| {conflict_examples} | {conflict_rate:.3f} | {cascade_conflict_accuracy:.3f} | {fusion_conflict_accuracy:.3f} | {conflict_gain:+.3f} |".format(
                **conflict
            ),
            "",
            "The disagreement subset is important because it isolates the cases where state and DAG evidence do not vote for the same action. That is where a unified decision space should have the clearest advantage over a rule-based cascade.",
            "",
            "## Workflow Reuse and Compression",
            "",
            "| Method | Best Threshold | Reuse Precision | Correct Step Recall | Compression Gain | Net Saved Steps | Dictionary Compression Gain | Covered Step Rate |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            "| Cascade | {threshold:.2f} | {reuse_precision:.3f} | {correct_step_recall:.3f} | {compression_gain:.3f} | {net_saved_steps} | ".format(
                **best_cascade
            )
            + f"{float(cascade_compression['compression_gain']):.3f} | {float(cascade_compression['covered_step_rate']):.3f} |",
            "| Unified | {threshold:.2f} | {reuse_precision:.3f} | {correct_step_recall:.3f} | {compression_gain:.3f} | {net_saved_steps} | ".format(
                **best_fusion
            )
            + f"{float(fusion_compression['compression_gain']):.3f} | {float(fusion_compression['covered_step_rate']):.3f} |",
            "",
            "## Top Unified Subworkflows",
            "",
            "| Task | Sequence | Length | Occurrences | Trace Support | Min Step Prob. | Success Rate | Value |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for candidate in fusion_candidates[:10]:
        lines.append(
            f"| {candidate.task_type} | {' -> '.join(candidate.sequence)} | {candidate.length} | "
            f"{candidate.occurrence_count} | {candidate.trace_support} | "
            f"{candidate.min_step_probability:.3f} | {candidate.success_rate:.3f} | {candidate.value_score:.3f} |"
        )

    conclusion = "supported" if float(value["delta_utility"]) >= 0 else "not supported on this run"
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            f"On this E2E run, the claim that unified state-prefix modelling improves the fusion-vs-cascade value is `{conclusion}` by the best-step-utility metric.",
            f"Prediction delta: accuracy `{float(value['delta_accuracy']):+.3f}`, macro recall `{float(value['delta_macro_recall']):+.3f}`. Workflow delta: correct step recall `{float(value['delta_correct_step_recall']):+.3f}`, compression gain `{float(value['delta_compression_gain']):+.3f}`, utility `{float(value['delta_utility']):+.3f}`.",
            "",
            "These deltas describe this dataset and this fixed cascade. The cause of a negative workflow "
            "delta is not identified: representation, smoothing, and metric choice require separate ablations. "
            "A positive prediction delta does not establish safer execution or faster convergence.",
            "",
            "## New Artifacts",
            "",
            "- `outputs/tables/fusion_vs_cascade_value.csv`",
            "- `outputs/tables/unified_information_gain.csv`",
            "- `outputs/tables/unified_context_stability.csv`",
            "- `outputs/tables/cascade_workflow_reuse.csv`",
            "- `outputs/tables/fusion_workflow_reuse.csv`",
            "- `outputs/tables/cascade_subworkflows.csv`",
            "- `outputs/tables/fusion_subworkflows.csv`",
            "- `outputs/tables/cascade_compression_summary.csv`",
            "- `outputs/tables/fusion_compression_summary.csv`",
            "- `outputs/figures/fusion_vs_cascade_value.png`",
            "- `outputs/figures/unified_information_gain.png`",
            "- `outputs/figures/fusion_cascade_reuse_comparison.png`",
            "- `outputs/figures/unified_context_stability.png`",
            "- `outputs/increments/unified_probabilistic_workflow_graph_report.md`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_report(
    path: Path,
    metrics: list[dict[str, float | int | str]],
    best_model: str,
    threshold_rows: list[dict[str, float | int]],
    n_events: int,
    n_train: int,
    n_test: int,
    used_synthetic_data: bool,
) -> None:
    best = next(row for row in metrics if row["model"] == best_model)
    best_threshold = max(threshold_rows, key=lambda row: float(row["net_token_savings"]))
    data_note = (
        "Built-in synthetic traces: a reproducible prototype, not an external benchmark."
        if used_synthetic_data
        else "Input trajectories supplied through the event-file interface; provenance requires separate review."
    )
    lines = [
        "# AgentFlowMiner / PAWM Experiment Report",
        "",
        "## Summary",
        "",
        data_note,
        f"Events: `{n_events}`; training steps: `{n_train}`; test steps: `{n_test}`.",
        f"Test-ranked model: `{best_model}`; accuracy `{float(best['accuracy']):.3f}`, macro recall `{float(best['macro_recall']):.3f}`.",
        "Accuracy and macro recall are core outcomes. This ranking and threshold sweep reuse the test set "
        "and are exploratory. NLL and Brier evaluate probability quality, not execution safety.",
        "",
        "## Model Comparison",
        "",
        "| Model | Accuracy | Macro Recall | Top-k Accuracy | NLL | Brier | Mean Confidence |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics:
        lines.append(
            "| {model} | {accuracy:.3f} | {macro_recall:.3f} | {top_k_accuracy:.3f} | "
            "{negative_log_likelihood:.3f} | {brier_score:.3f} | {mean_confidence:.3f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Confidence-Gated Cost Proxy",
            "",
            f"The highest token proxy occurs at threshold `{float(best_threshold['threshold']):.2f}`: "
            f"reuse coverage = `{float(best_threshold['reuse_coverage']):.3f}`，"
            f"correct reuse recall = `{float(best_threshold['correct_reuse_recall']):.3f}`，"
            f"net token savings = `{int(best_threshold['net_token_savings'])}`.",
            "",
            "The proxy assumes 1,200 tokens per skipped planning decision and 2,400 tokens per wrong "
            "accepted prediction. It is not measured savings. Higher thresholds may trade coverage for "
            "precision; the trade-off need not be monotonic in all datasets.",
            "",
            "## Figures",
            "",
            "- [State-action probabilities](figures/state_action_heatmap.png)",
            "- [State-action network](figures/transition_network.png)",
            "- [Confidence bins](figures/confidence_accuracy.png)",
            "- [Assumed cost proxy](figures/cost_savings.png)",
            "- [Per-tool recall](figures/per_tool_recall.png)",
            "- [Prefix DAG](figures/dag_workflow_graph.png)",
            "- [Joint versus cascade](figures/fusion_vs_cascade_value.png)",
            "- [Training information](figures/unified_information_gain.png)",
            "- [Retrospective windows](figures/fusion_cascade_reuse_comparison.png)",
            "- [Training contexts](figures/unified_context_stability.png)",
            "",
            "## Limits and Next Experiments",
            "",
            "1. Export executable benchmark traces with pre-action context and independent outcome labels.",
            "2. Separate train/dev/test tasks and compare state granularity with a tuned cascade.",
            "3. Evaluate actual workflow outcomes and costs; do not equate retrospective window precision "
            "or dictionary compression with online success or removed API calls.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiment(
    raw_path: str | Path | None = None,
    output_dir: str | Path = "outputs",
    data_dir: str | Path = "data",
    n_traces: int = 240,
    seed: int = 13,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    data_dir = Path(data_dir)
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    used_synthetic_data = raw_path is None
    if raw_path is None:
        events = generate_synthetic_events(n_traces=n_traces, seed=seed)
        raw_path = data_dir / "raw" / "sample_agent_traces.jsonl"
        write_jsonl(raw_path, (event_to_mapping(event) for event in events))
    else:
        events = read_events(raw_path)

    examples = build_examples(events)
    train, test = split_by_trace(examples, train_fraction=0.7)
    labels = sorted({example.action for example in train + test})

    write_csv(
        data_dir / "processed" / "examples.csv",
        _example_rows(examples),
        ["trace_id", "step_index", "state", "history", "action", "success", "cost_tokens", "latency_ms"],
    )

    models = [
        MajorityActionModel(labels=labels, alpha=1.0),
        BigramActionModel(labels=labels, alpha=1.0),
        StateActionModel(labels=labels, alpha=0.5),
        SecondOrderStateModel(labels=labels, alpha=0.5),
        DAGWorkflowModel(labels=labels, alpha=0.5, max_depth=4),
        CascadeStateDagModel(labels=labels, alpha=0.5, max_depth=4),
        StateConditionedWorkflowGraphModel(labels=labels, alpha=0.5, max_depth=4),
    ]

    metrics: list[dict[str, float | int | str]] = []
    prediction_payload: dict[str, object] = {}
    prediction_lists = {}
    for model in models:
        model.fit(train)
        row, predictions = evaluate_model(model.name, model, test, labels, top_k=min(3, len(labels)))
        metrics.append(row)
        prediction_lists[model.name] = predictions
        prediction_payload[model.name] = prediction_json_rows(predictions)

    best_model = max(metrics, key=lambda row: (float(row["macro_recall"]), float(row["accuracy"])))["model"]
    state_model = next(model for model in models if model.name == "state_markov")
    dag_model = next(model for model in models if model.name == "dag_workflow_graph")
    cascade_model = next(model for model in models if model.name == "cascade_state_dag")
    fusion_model = next(model for model in models if model.name == "state_conditioned_workflow_graph")
    best_predictions = prediction_lists[str(best_model)]
    state_predictions = prediction_lists["state_markov"]
    dag_predictions = prediction_lists["dag_workflow_graph"]
    cascade_predictions = prediction_lists["cascade_state_dag"]
    fusion_predictions = prediction_lists["state_conditioned_workflow_graph"]
    threshold_rows = threshold_curve(best_predictions, labels)
    dag_threshold_rows = threshold_curve(dag_predictions, labels)
    calibration_rows = calibration_bins(best_predictions, bins=10)
    recall_rows = per_tool_recall_rows(best_predictions, labels)
    confusion_rows = confusion_table(best_predictions, labels)
    assert isinstance(dag_model, DAGWorkflowModel)
    dag_edge_rows = _dag_edge_rows(dag_model)
    dag_depth_rows = _dag_depth_rows(dag_model, test)
    subworkflow_candidates = mine_reusable_subworkflows(dag_model, train)
    subworkflow_rows = _subworkflow_rows(subworkflow_candidates)
    dag_reuse_rows = dag_workflow_reuse_curve(dag_model, test)
    compression_summary = compress_with_subworkflows(subworkflow_candidates, test)
    assert isinstance(cascade_model, CascadeStateDagModel)
    assert isinstance(fusion_model, StateConditionedWorkflowGraphModel)
    information_rows = conditional_information_rows(train, max_depth=4)
    conflict_rows = conflict_gain_rows(
        state_predictions,
        dag_predictions,
        cascade_predictions,
        fusion_predictions,
    )
    cascade_reuse_rows = model_workflow_reuse_curve(cascade_model, test)
    fusion_reuse_rows = model_workflow_reuse_curve(fusion_model, test)
    cascade_candidates = mine_probabilistic_subworkflows(cascade_model, train)
    fusion_candidates = mine_probabilistic_subworkflows(fusion_model, train)
    cascade_subworkflow_rows = _subworkflow_rows(cascade_candidates)
    fusion_subworkflow_rows = _subworkflow_rows(fusion_candidates)
    cascade_compression_summary = compress_with_subworkflows(cascade_candidates, test)
    fusion_compression_summary = compress_with_subworkflows(fusion_candidates, test)
    stability_rows = _context_stability_rows(fusion_model)
    best_cascade_reuse = _best_reuse_row(cascade_reuse_rows)
    best_fusion_reuse = _best_reuse_row(fusion_reuse_rows)
    value_rows: list[dict[str, float | int]] = metric_delta_rows(
        _metric_by_model(metrics, "cascade_state_dag"),
        _metric_by_model(metrics, "state_conditioned_workflow_graph"),
    )
    value_rows[0].update(
        {
            "conflict_rate": float(conflict_rows[0]["conflict_rate"]),
            "conflict_gain": float(conflict_rows[0]["conflict_gain"]),
            "delta_reuse_precision": float(best_fusion_reuse["reuse_precision"])
            - float(best_cascade_reuse["reuse_precision"]),
            "delta_correct_step_recall": float(best_fusion_reuse["correct_step_recall"])
            - float(best_cascade_reuse["correct_step_recall"]),
            "delta_false_reuse_rate": float(best_cascade_reuse["false_reuse_rate"])
            - float(best_fusion_reuse["false_reuse_rate"]),
            "delta_compression_gain": float(fusion_compression_summary["compression_gain"])
            - float(cascade_compression_summary["compression_gain"]),
            "delta_covered_step_rate": float(fusion_compression_summary["covered_step_rate"])
            - float(cascade_compression_summary["covered_step_rate"]),
            "delta_utility": float(best_fusion_reuse["net_saved_steps"])
            - float(best_cascade_reuse["net_saved_steps"]),
        }
    )

    write_csv(
        tables_dir / "metrics.csv",
        metrics,
        [
            "model",
            "n_test",
            "accuracy",
            "macro_recall",
            "top_k_accuracy",
            "negative_log_likelihood",
            "brier_score",
            "mean_confidence",
        ],
    )
    write_csv(
        tables_dir / "dag_edges.csv",
        dag_edge_rows,
        ["task_type", "source", "action", "target", "count", "probability"],
    )
    write_csv(
        tables_dir / "dag_match_depth.csv",
        dag_depth_rows,
        ["trace_id", "step_index", "task_type", "history", "matched_depth", "truth"],
    )
    write_csv(
        tables_dir / "dag_subworkflows.csv",
        subworkflow_rows,
        [
            "task_type",
            "sequence",
            "length",
            "occurrence_count",
            "trace_support",
            "path_probability",
            "min_step_probability",
            "success_rate",
            "mean_tokens_per_occurrence",
            "saved_steps_per_use",
            "value_score",
        ],
    )
    write_csv(
        tables_dir / "dag_workflow_reuse.csv",
        dag_reuse_rows,
        [
            "threshold",
            "raw_steps",
            "compressed_units",
            "proposals",
            "correct_reuses",
            "wrong_reuses",
            "reuse_precision",
            "false_reuse_rate",
            "proposed_step_rate",
            "correct_step_recall",
            "covered_steps",
            "mean_reuse_length",
            "planner_decisions_saved",
            "compression_ratio",
            "compression_gain",
            "net_saved_steps",
        ],
    )
    write_csv(
        tables_dir / "dag_compression_summary.csv",
        _single_row(compression_summary),
        [
            "candidate_count",
            "raw_steps",
            "compressed_units",
            "macro_uses",
            "covered_steps",
            "covered_step_rate",
            "mean_macro_length",
            "planner_decisions_saved",
            "compression_ratio",
            "compression_gain",
        ],
    )
    write_csv(
        tables_dir / "unified_information_gain.csv",
        information_rows,
        [
            "n_examples",
            "max_depth",
            "h_action_given_state",
            "h_action_given_prefix",
            "h_action_given_state_prefix",
            "i_action_prefix_given_state",
            "i_action_state_given_prefix",
            "joint_entropy_reduction_vs_state",
            "joint_entropy_reduction_vs_prefix",
        ],
    )
    write_csv(
        tables_dir / "fusion_vs_cascade_conflicts.csv",
        conflict_rows,
        [
            "conflict_examples",
            "conflict_rate",
            "cascade_conflict_accuracy",
            "fusion_conflict_accuracy",
            "conflict_gain",
        ],
    )
    write_csv(
        tables_dir / "fusion_vs_cascade_value.csv",
        value_rows,
        [
            "delta_accuracy",
            "delta_macro_recall",
            "delta_top_k_accuracy",
            "delta_nll",
            "delta_brier",
            "delta_mean_confidence",
            "conflict_rate",
            "conflict_gain",
            "delta_reuse_precision",
            "delta_correct_step_recall",
            "delta_false_reuse_rate",
            "delta_compression_gain",
            "delta_covered_step_rate",
            "delta_utility",
        ],
    )
    write_csv(
        tables_dir / "unified_context_stability.csv",
        stability_rows,
        ["state", "task_type", "prefix", "support", "top_action", "confidence", "entropy"],
    )
    workflow_reuse_fieldnames = [
        "threshold",
        "raw_steps",
        "compressed_units",
        "proposals",
        "correct_reuses",
        "wrong_reuses",
        "reuse_precision",
        "false_reuse_rate",
        "proposed_step_rate",
        "correct_step_recall",
        "covered_steps",
        "mean_reuse_length",
        "planner_decisions_saved",
        "compression_ratio",
        "compression_gain",
        "net_saved_steps",
    ]
    write_csv(tables_dir / "cascade_workflow_reuse.csv", cascade_reuse_rows, workflow_reuse_fieldnames)
    write_csv(tables_dir / "fusion_workflow_reuse.csv", fusion_reuse_rows, workflow_reuse_fieldnames)
    subworkflow_fieldnames = [
        "task_type",
        "sequence",
        "length",
        "occurrence_count",
        "trace_support",
        "path_probability",
        "min_step_probability",
        "success_rate",
        "mean_tokens_per_occurrence",
        "saved_steps_per_use",
        "value_score",
    ]
    write_csv(tables_dir / "cascade_subworkflows.csv", cascade_subworkflow_rows, subworkflow_fieldnames)
    write_csv(tables_dir / "fusion_subworkflows.csv", fusion_subworkflow_rows, subworkflow_fieldnames)
    compression_fieldnames = [
        "candidate_count",
        "raw_steps",
        "compressed_units",
        "macro_uses",
        "covered_steps",
        "covered_step_rate",
        "mean_macro_length",
        "planner_decisions_saved",
        "compression_ratio",
        "compression_gain",
    ]
    write_csv(
        tables_dir / "cascade_compression_summary.csv",
        _single_row(cascade_compression_summary),
        compression_fieldnames,
    )
    write_csv(
        tables_dir / "fusion_compression_summary.csv",
        _single_row(fusion_compression_summary),
        compression_fieldnames,
    )
    write_csv(
        tables_dir / "threshold_curve.csv",
        threshold_rows,
        [
            "threshold",
            "reuse_coverage",
            "gated_accuracy",
            "conservative_recall",
            "correct_reuse_recall",
            "false_reuse_rate",
            "planner_calls_saved",
            "gross_token_savings",
            "penalty_tokens",
            "net_token_savings",
        ],
    )
    write_csv(
        tables_dir / "dag_threshold_curve.csv",
        dag_threshold_rows,
        [
            "threshold",
            "reuse_coverage",
            "gated_accuracy",
            "conservative_recall",
            "correct_reuse_recall",
            "false_reuse_rate",
            "planner_calls_saved",
            "gross_token_savings",
            "penalty_tokens",
            "net_token_savings",
        ],
    )
    write_csv(
        tables_dir / "calibration_bins.csv",
        calibration_rows,
        ["bin_lower", "bin_upper", "count", "mean_confidence", "accuracy"],
    )
    write_csv(tables_dir / "per_tool_recall.csv", recall_rows, ["tool_type", "support", "recall"])
    write_csv(tables_dir / "confusion_table.csv", confusion_rows, ["truth", "predicted", "count"])
    write_csv(
        tables_dir / "predictions.csv",
        prediction_rows(best_predictions),
        ["trace_id", "step_index", "truth", "predicted", "confidence", "correct"],
    )
    _write_json(tables_dir / "predictions.json", prediction_payload)

    assert isinstance(state_model, StateActionModel)
    plot_state_action_heatmap(state_model, labels, figures_dir / "state_action_heatmap.png")
    plot_transition_network(state_model, labels, figures_dir / "transition_network.png")
    plot_confidence_accuracy(calibration_rows, figures_dir / "confidence_accuracy.png")
    plot_cost_savings(threshold_rows, figures_dir / "cost_savings.png")
    plot_per_tool_recall(recall_rows, figures_dir / "per_tool_recall.png")
    plot_dag_workflow_graph(dag_model, figures_dir / "dag_workflow_graph.png")
    plot_dag_reuse_compression(dag_reuse_rows, figures_dir / "dag_reuse_compression.png")
    plot_subworkflow_candidates(subworkflow_candidates, figures_dir / "dag_subworkflow_discovery.png")
    plot_fusion_vs_cascade_deltas(value_rows, figures_dir / "fusion_vs_cascade_value.png")
    plot_information_gain(information_rows, figures_dir / "unified_information_gain.png")
    plot_workflow_reuse_comparison(
        cascade_reuse_rows,
        fusion_reuse_rows,
        figures_dir / "fusion_cascade_reuse_comparison.png",
    )
    plot_context_stability_scatter(stability_rows, figures_dir / "unified_context_stability.png")
    plot_subworkflow_candidates(fusion_candidates, figures_dir / "unified_subworkflow_discovery.png")

    _write_report(
        output_dir / "report.md",
        metrics=metrics,
        best_model=str(best_model),
        threshold_rows=threshold_rows,
        n_events=len(events),
        n_train=len(train),
        n_test=len(test),
        used_synthetic_data=used_synthetic_data,
    )
    _write_dag_increment_report(
        output_dir / "increments" / "dag_model_report.md",
        metrics=metrics,
        threshold_rows=dag_threshold_rows,
        dag_edges=dag_edge_rows,
    )
    _write_dag_workflow_reuse_report(
        output_dir / "increments" / "dag_workflow_reuse_e2e_report.md",
        candidates=subworkflow_candidates,
        reuse_rows=dag_reuse_rows,
        compression_summary=compression_summary,
    )
    _write_unified_increment_report(
        output_dir / "increments" / "unified_probabilistic_workflow_graph_report.md",
        metrics=metrics,
        information_rows=information_rows,
        conflict_rows=conflict_rows,
        value_rows=value_rows,
        cascade_reuse_rows=cascade_reuse_rows,
        fusion_reuse_rows=fusion_reuse_rows,
        cascade_compression=cascade_compression_summary,
        fusion_compression=fusion_compression_summary,
        fusion_candidates=fusion_candidates,
    )

    return {
        "raw_path": str(raw_path),
        "best_model": best_model,
        "metrics": metrics,
        "dag_workflow_reuse": max(
            dag_reuse_rows,
            key=lambda row: (float(row["net_saved_steps"]), float(row["reuse_precision"])),
        ),
        "dag_compression_summary": compression_summary,
        "fusion_vs_cascade_value": value_rows[0],
        "fusion_workflow_reuse": best_fusion_reuse,
        "fusion_compression_summary": fusion_compression_summary,
        "output_dir": str(output_dir),
        "n_events": len(events),
        "n_train": len(train),
        "n_test": len(test),
    }
