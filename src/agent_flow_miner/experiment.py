from __future__ import annotations

import json
from pathlib import Path

from .dag_model import DAGWorkflowModel
from .evaluation import (
    calibration_bins,
    confusion_table,
    evaluate_model,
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
from .visualization import (
    plot_dag_workflow_graph,
    plot_dag_reuse_compression,
    plot_confidence_accuracy,
    plot_cost_savings,
    plot_per_tool_recall,
    plot_state_action_heatmap,
    plot_subworkflow_candidates,
    plot_transition_network,
)
from .workflow_mining import (
    SubworkflowCandidate,
    compress_with_subworkflows,
    dag_workflow_reuse_curve,
    mine_reusable_subworkflows,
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


def _single_row(row: dict[str, float | int]) -> list[dict[str, float | int]]:
    return [row]


def _metric_by_model(metrics: list[dict[str, float | int | str]], model_name: str) -> dict[str, float | int | str]:
    return next(row for row in metrics if row["model"] == model_name)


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
        "# Incremental E2E Report: DAG Workflow Graph Model",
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
            "- If DAG outperforms the state model, the trace prefix contains reusable workflow-order information beyond the hand-built state tuple.",
            "- If DAG underperforms on real data, the likely causes are prefix sparsity, cross-task workflow variation, or noisy action normalization.",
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
        "# Incremental E2E Report: DAG Workflow Reuse, Compression, and Subworkflow Discovery",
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
        "with enough occurrence support, high step probability, high path probability, and high success rate. Compression value is measured by replacing `|pi|` individual decisions with one macro unit, saving `|pi| - 1` planner decisions per successful reuse.",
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
        "本次运行使用内置合成轨迹样例，用于验证代码闭环；正式论文实验应替换为 AppWorld、BFCL 或 ToolBench 等公开轨迹。"
        if used_synthetic_data
        else "本次运行使用用户提供的轨迹文件。"
    )
    lines = [
        "# AgentFlowMiner 实验报告",
        "",
        "## 摘要",
        "",
        data_note,
        f"共读取 `{n_events}` 条事件，构造训练样本 `{n_train}` 条、测试样本 `{n_test}` 条。",
        f"当前主模型为 `{best_model}`，测试集 accuracy = `{float(best['accuracy']):.3f}`，macro recall = `{float(best['macro_recall']):.3f}`。",
        "准确率与召回率被作为核心目标：accuracy 衡量整体 next-tool 预测命中率，macro recall 衡量各工具类别是否被均衡找回。",
        "",
        "## 模型对比",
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
            "## 置信度门控价值",
            "",
            f"在当前 token 成本假设下，净节省最高的阈值是 `{float(best_threshold['threshold']):.2f}`，"
            f"reuse coverage = `{float(best_threshold['reuse_coverage']):.3f}`，"
            f"correct reuse recall = `{float(best_threshold['correct_reuse_recall']):.3f}`，"
            f"net token savings = `{int(best_threshold['net_token_savings'])}`。",
            "",
            "解释：阈值越高，错误复用风险通常越低，但可复用机会的召回率也会下降。因此本项目不只报告节省成本，还同时报告 recall，避免把模型调成“只在极少数简单状态上工作”。",
            "",
            "## 图表索引",
            "",
            "- `outputs/figures/state_action_heatmap.png`: 状态到动作的概率热力图",
            "- `outputs/figures/transition_network.png`: 高概率状态-动作网络图",
            "- `outputs/figures/confidence_accuracy.png`: 置信度与准确率校准曲线",
            "- `outputs/figures/cost_savings.png`: 置信度门控下的召回率和成本节省曲线",
            "- `outputs/figures/per_tool_recall.png`: 每类工具召回率",
            "- `outputs/figures/dag_workflow_graph.png`: DAG 动作前缀工作流图",
            "",
            "## 下一步",
            "",
            "1. 将 `data/raw/sample_agent_traces.jsonl` 替换为公开数据集导出的真实工具调用轨迹。",
            "2. 比较不同状态抽象粒度对 accuracy 和 recall 的影响。",
            "3. 在高置信连续转移上抽取 DAG 子流程，并评估 workflow 复用价值。",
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
    best_predictions = prediction_lists[str(best_model)]
    dag_predictions = prediction_lists["dag_workflow_graph"]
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

    return {
        "raw_path": str(raw_path),
        "best_model": best_model,
        "metrics": metrics,
        "dag_workflow_reuse": max(
            dag_reuse_rows,
            key=lambda row: (float(row["net_saved_steps"]), float(row["reuse_precision"])),
        ),
        "dag_compression_summary": compression_summary,
        "output_dir": str(output_dir),
        "n_events": len(events),
        "n_train": len(train),
        "n_test": len(test),
    }
