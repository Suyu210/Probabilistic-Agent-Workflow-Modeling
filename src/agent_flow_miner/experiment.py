from __future__ import annotations

import json
from pathlib import Path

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
    plot_confidence_accuracy,
    plot_cost_savings,
    plot_per_tool_recall,
    plot_state_action_heatmap,
    plot_transition_network,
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
                "action": example.action,
                "success": int(example.success),
                "cost_tokens": example.cost_tokens,
                "latency_ms": example.latency_ms,
            }
        )
    return rows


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
        ["trace_id", "step_index", "state", "action", "success", "cost_tokens", "latency_ms"],
    )

    models = [
        MajorityActionModel(labels=labels, alpha=1.0),
        BigramActionModel(labels=labels, alpha=1.0),
        StateActionModel(labels=labels, alpha=0.5),
        SecondOrderStateModel(labels=labels, alpha=0.5),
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
    best_predictions = prediction_lists[str(best_model)]
    threshold_rows = threshold_curve(best_predictions, labels)
    calibration_rows = calibration_bins(best_predictions, bins=10)
    recall_rows = per_tool_recall_rows(best_predictions, labels)
    confusion_rows = confusion_table(best_predictions, labels)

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

    return {
        "raw_path": str(raw_path),
        "best_model": best_model,
        "metrics": metrics,
        "output_dir": str(output_dir),
        "n_events": len(events),
        "n_train": len(train),
        "n_test": len(test),
    }

