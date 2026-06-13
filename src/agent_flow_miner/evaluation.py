from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import asdict

from .models import ProbabilisticModel, predict_from_probabilities
from .schema import Example, Prediction


def split_by_trace(
    examples: list[Example], train_fraction: float = 0.7
) -> tuple[list[Example], list[Example]]:
    trace_ids = sorted({example.trace_id for example in examples})
    cutoff = max(1, int(len(trace_ids) * train_fraction))
    train_ids = set(trace_ids[:cutoff])
    train = [example for example in examples if example.trace_id in train_ids]
    test = [example for example in examples if example.trace_id not in train_ids]
    return train, test


def top_k_hit(probabilities: dict[str, float], truth: str, k: int) -> bool:
    ranked = sorted(probabilities.items(), key=lambda pair: (-pair[1], pair[0]))
    return truth in {label for label, _ in ranked[:k]}


def macro_recall(predictions: list[Prediction], labels: list[str]) -> float:
    recalls = per_class_recall(predictions, labels)
    if not recalls:
        return 0.0
    return sum(recalls.values()) / len(recalls)


def per_class_recall(predictions: list[Prediction], labels: list[str]) -> dict[str, float]:
    by_label = {label: {"tp": 0, "fn": 0} for label in labels}
    for prediction in predictions:
        row = by_label.setdefault(prediction.truth, {"tp": 0, "fn": 0})
        if prediction.predicted == prediction.truth:
            row["tp"] += 1
        else:
            row["fn"] += 1
    return {
        label: counts["tp"] / (counts["tp"] + counts["fn"])
        for label, counts in by_label.items()
        if counts["tp"] + counts["fn"] > 0
    }


def negative_log_likelihood(predictions: list[Prediction], epsilon: float = 1e-12) -> float:
    if not predictions:
        return 0.0
    total = 0.0
    for prediction in predictions:
        prob = max(prediction.probabilities.get(prediction.truth, 0.0), epsilon)
        total += -math.log(prob)
    return total / len(predictions)


def multiclass_brier_score(predictions: list[Prediction], labels: list[str]) -> float:
    if not predictions:
        return 0.0
    total = 0.0
    for prediction in predictions:
        for label in labels:
            observed = 1.0 if label == prediction.truth else 0.0
            total += (prediction.probabilities.get(label, 0.0) - observed) ** 2
    return total / len(predictions)


def evaluate_model(
    name: str,
    model: ProbabilisticModel,
    examples: list[Example],
    labels: list[str],
    top_k: int = 3,
) -> tuple[dict[str, float | int | str], list[Prediction]]:
    predictions = [
        predict_from_probabilities(example, model.predict_proba(example)) for example in examples
    ]
    n = len(predictions)
    correct = sum(1 for prediction in predictions if prediction.predicted == prediction.truth)
    top_k_correct = sum(
        1 for prediction in predictions if top_k_hit(prediction.probabilities, prediction.truth, top_k)
    )
    metrics: dict[str, float | int | str] = {
        "model": name,
        "n_test": n,
        "accuracy": correct / n if n else 0.0,
        "macro_recall": macro_recall(predictions, labels),
        "top_k_accuracy": top_k_correct / n if n else 0.0,
        "negative_log_likelihood": negative_log_likelihood(predictions),
        "brier_score": multiclass_brier_score(predictions, labels),
        "mean_confidence": sum(pred.confidence for pred in predictions) / n if n else 0.0,
    }
    return metrics, predictions


def confusion_table(predictions: list[Prediction], labels: list[str]) -> list[dict[str, str | int]]:
    counts: Counter[tuple[str, str]] = Counter((pred.truth, pred.predicted) for pred in predictions)
    rows: list[dict[str, str | int]] = []
    for truth in labels:
        for predicted in labels:
            count = counts[(truth, predicted)]
            if count:
                rows.append({"truth": truth, "predicted": predicted, "count": count})
    return rows


def per_tool_recall_rows(predictions: list[Prediction], labels: list[str]) -> list[dict[str, str | int | float]]:
    supports = Counter(pred.truth for pred in predictions)
    recalls = per_class_recall(predictions, labels)
    rows = []
    for label in labels:
        if supports[label] == 0:
            continue
        rows.append(
            {
                "tool_type": label,
                "support": supports[label],
                "recall": recalls.get(label, 0.0),
            }
        )
    return sorted(rows, key=lambda row: (-float(row["recall"]), str(row["tool_type"])))


def calibration_bins(predictions: list[Prediction], bins: int = 10) -> list[dict[str, float | int]]:
    if not predictions:
        return []
    bucket_rows: dict[int, list[Prediction]] = defaultdict(list)
    for prediction in predictions:
        index = min(bins - 1, int(prediction.confidence * bins))
        bucket_rows[index].append(prediction)

    rows: list[dict[str, float | int]] = []
    for index in range(bins):
        rows_in_bucket = bucket_rows.get(index, [])
        if not rows_in_bucket:
            continue
        lower = index / bins
        upper = (index + 1) / bins
        accuracy = sum(row.predicted == row.truth for row in rows_in_bucket) / len(rows_in_bucket)
        mean_confidence = sum(row.confidence for row in rows_in_bucket) / len(rows_in_bucket)
        rows.append(
            {
                "bin_lower": lower,
                "bin_upper": upper,
                "count": len(rows_in_bucket),
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
            }
        )
    return rows


def threshold_curve(
    predictions: list[Prediction],
    labels: list[str],
    planner_token_cost: int = 1200,
    wrong_reuse_penalty_tokens: int = 2400,
    thresholds: list[float] | None = None,
) -> list[dict[str, float | int]]:
    """Evaluate confidence-gated workflow reuse.

    Conservative recall treats every non-reused example as a false negative for
    reusable-action recovery, which exposes how much recall is sacrificed when
    thresholds become too strict.
    """

    if thresholds is None:
        thresholds = [round(i / 20, 2) for i in range(0, 20)]
    n = len(predictions)
    rows: list[dict[str, float | int]] = []
    for threshold in thresholds:
        gated = [pred for pred in predictions if pred.confidence >= threshold]
        gated_predictions = [
            Prediction(
                truth=pred.truth,
                predicted=pred.predicted if pred.confidence >= threshold else "__not_reused__",
                confidence=pred.confidence,
                probabilities=pred.probabilities,
                trace_id=pred.trace_id,
                step_index=pred.step_index,
            )
            for pred in predictions
        ]
        correct_reuse = sum(pred.predicted == pred.truth for pred in gated)
        wrong_reuse = len(gated) - correct_reuse
        saved_planner_calls = len(gated)
        gross_token_savings = saved_planner_calls * planner_token_cost
        penalty_tokens = wrong_reuse * wrong_reuse_penalty_tokens
        rows.append(
            {
                "threshold": threshold,
                "reuse_coverage": len(gated) / n if n else 0.0,
                "gated_accuracy": correct_reuse / len(gated) if gated else 0.0,
                "conservative_recall": macro_recall(gated_predictions, labels),
                "correct_reuse_recall": correct_reuse / n if n else 0.0,
                "false_reuse_rate": wrong_reuse / len(gated) if gated else 0.0,
                "planner_calls_saved": saved_planner_calls,
                "gross_token_savings": gross_token_savings,
                "penalty_tokens": penalty_tokens,
                "net_token_savings": gross_token_savings - penalty_tokens,
            }
        )
    return rows


def prediction_rows(predictions: list[Prediction]) -> list[dict[str, str | float | int]]:
    rows = []
    for prediction in predictions:
        rows.append(
            {
                "trace_id": prediction.trace_id,
                "step_index": prediction.step_index,
                "truth": prediction.truth,
                "predicted": prediction.predicted,
                "confidence": prediction.confidence,
                "correct": int(prediction.truth == prediction.predicted),
            }
        )
    return rows


def prediction_json_rows(predictions: list[Prediction]) -> list[dict[str, object]]:
    return [asdict(prediction) for prediction in predictions]


def empirical_conditional_entropy(
    examples: list[Example],
    group_key,
) -> float:
    """Estimate H(A | group) from empirical counts."""

    if not examples:
        return 0.0
    grouped: dict[object, Counter[str]] = defaultdict(Counter)
    for example in examples:
        grouped[group_key(example)][example.action] += 1
    total = len(examples)
    entropy_sum = 0.0
    for counts in grouped.values():
        group_total = sum(counts.values())
        if group_total == 0:
            continue
        group_entropy = 0.0
        for count in counts.values():
            probability = count / group_total
            group_entropy += -probability * math.log2(probability)
        entropy_sum += (group_total / total) * group_entropy
    return entropy_sum


def conditional_information_rows(examples: list[Example], max_depth: int = 4) -> list[dict[str, float | int]]:
    """Estimate entropy reductions from state and workflow-prefix information."""

    h_state = empirical_conditional_entropy(examples, lambda item: item.state.key())
    h_prefix = empirical_conditional_entropy(
        examples,
        lambda item: (item.state.task_type, item.history[-max_depth:]),
    )
    h_joint = empirical_conditional_entropy(
        examples,
        lambda item: (item.state.key(), item.state.task_type, item.history[-max_depth:]),
    )
    return [
        {
            "n_examples": len(examples),
            "max_depth": max_depth,
            "h_action_given_state": h_state,
            "h_action_given_prefix": h_prefix,
            "h_action_given_state_prefix": h_joint,
            "i_action_prefix_given_state": h_state - h_joint,
            "i_action_state_given_prefix": h_prefix - h_joint,
            "joint_entropy_reduction_vs_state": h_state - h_joint,
            "joint_entropy_reduction_vs_prefix": h_prefix - h_joint,
        }
    ]


def conflict_gain_rows(
    state_predictions: list[Prediction],
    dag_predictions: list[Prediction],
    cascade_predictions: list[Prediction],
    fusion_predictions: list[Prediction],
) -> list[dict[str, float | int]]:
    """Measure fusion value on examples where state and DAG disagree."""

    n = min(
        len(state_predictions),
        len(dag_predictions),
        len(cascade_predictions),
        len(fusion_predictions),
    )
    conflict_indexes = [
        index
        for index in range(n)
        if state_predictions[index].predicted != dag_predictions[index].predicted
    ]
    if not conflict_indexes:
        return [
            {
                "conflict_examples": 0,
                "conflict_rate": 0.0,
                "cascade_conflict_accuracy": 0.0,
                "fusion_conflict_accuracy": 0.0,
                "conflict_gain": 0.0,
            }
        ]

    cascade_correct = sum(
        cascade_predictions[index].predicted == cascade_predictions[index].truth
        for index in conflict_indexes
    )
    fusion_correct = sum(
        fusion_predictions[index].predicted == fusion_predictions[index].truth
        for index in conflict_indexes
    )
    cascade_accuracy = cascade_correct / len(conflict_indexes)
    fusion_accuracy = fusion_correct / len(conflict_indexes)
    return [
        {
            "conflict_examples": len(conflict_indexes),
            "conflict_rate": len(conflict_indexes) / n if n else 0.0,
            "cascade_conflict_accuracy": cascade_accuracy,
            "fusion_conflict_accuracy": fusion_accuracy,
            "conflict_gain": fusion_accuracy - cascade_accuracy,
        }
    ]


def metric_delta_rows(
    cascade_metrics: dict[str, float | int | str],
    fusion_metrics: dict[str, float | int | str],
) -> list[dict[str, float]]:
    return [
        {
            "delta_accuracy": float(fusion_metrics["accuracy"]) - float(cascade_metrics["accuracy"]),
            "delta_macro_recall": float(fusion_metrics["macro_recall"]) - float(cascade_metrics["macro_recall"]),
            "delta_top_k_accuracy": float(fusion_metrics["top_k_accuracy"]) - float(cascade_metrics["top_k_accuracy"]),
            "delta_nll": float(cascade_metrics["negative_log_likelihood"])
            - float(fusion_metrics["negative_log_likelihood"]),
            "delta_brier": float(cascade_metrics["brier_score"]) - float(fusion_metrics["brier_score"]),
            "delta_mean_confidence": float(fusion_metrics["mean_confidence"])
            - float(cascade_metrics["mean_confidence"]),
        }
    ]
