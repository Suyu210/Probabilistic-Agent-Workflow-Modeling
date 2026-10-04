from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from .dag_model import DAGWorkflowModel
from .models import StateActionModel
from .workflow_mining import SubworkflowCandidate


def _finish(path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_state_action_heatmap(
    model: StateActionModel, labels: list[str], path: str | Path, top_n: int = 14
) -> None:
    rows = model.probabilities_by_state()[:top_n]
    if not rows:
        return
    state_labels = ["|".join(key[:3]) + f"|n={count}" for key, count, _ in rows]
    matrix = np.array([[probabilities[label] for label in labels] for _, _, probabilities in rows])

    height = max(4.5, 0.38 * len(rows))
    width = max(8.0, 0.45 * len(labels))
    plt.figure(figsize=(width, height))
    plt.imshow(matrix, aspect="auto", cmap="viridis", vmin=0, vmax=max(0.01, matrix.max()))
    plt.colorbar(label="P(action | state)")
    plt.yticks(range(len(state_labels)), state_labels, fontsize=7)
    plt.xticks(range(len(labels)), labels, rotation=55, ha="right", fontsize=7)
    plt.title("State-Action Probabilities\nMost frequent training states; smoothed conditional distributions")
    _finish(path)


def plot_transition_network(
    model: StateActionModel,
    labels: list[str],
    path: str | Path,
    min_probability: float = 0.28,
    max_states: int = 12,
) -> None:
    graph = nx.DiGraph()
    rows = model.probabilities_by_state()[:max_states]
    state_nodes: list[str] = []
    action_nodes: set[str] = set()
    edge_labels: dict[tuple[str, str], float] = {}

    for index, (key, count, probabilities) in enumerate(rows):
        state_node = f"S{index}: {key[0]}/{key[1]}\nprev={key[2]} n={count}"
        state_nodes.append(state_node)
        graph.add_node(state_node, kind="state")
        for action, probability in probabilities.items():
            if probability >= min_probability:
                action_node = f"A: {action}"
                action_nodes.add(action_node)
                graph.add_node(action_node, kind="action")
                graph.add_edge(state_node, action_node, weight=probability)
                edge_labels[(state_node, action_node)] = probability

    action_node_list = sorted(action_nodes)
    height = max(7.0, 0.65 * max(len(state_nodes), len(action_node_list)))
    plt.figure(figsize=(13, height))
    if graph.number_of_edges() == 0:
        plt.text(0.5, 0.5, "No transition exceeds threshold", ha="center", va="center")
        plt.axis("off")
        _finish(path)
        return

    positions = {}
    max_y = max(len(state_nodes), 1)
    for index, node in enumerate(state_nodes):
        positions[node] = (0.0, max_y - index)
    if len(action_node_list) == 1:
        positions[action_node_list[0]] = (1.25, max_y / 2)
    else:
        for index, node in enumerate(action_node_list):
            y_value = max_y - index * (max_y - 1) / (len(action_node_list) - 1)
            positions[node] = (1.25, y_value)

    edge_widths = [1.0 + 5.0 * graph.edges[edge]["weight"] for edge in graph.edges]

    nx.draw_networkx_nodes(graph, positions, nodelist=state_nodes, node_color="#B9CDE1", node_size=460)
    nx.draw_networkx_nodes(graph, positions, nodelist=action_node_list, node_color="#E18B35", node_size=120)
    nx.draw_networkx_edges(
        graph,
        positions,
        arrows=True,
        arrowstyle="-|>",
        width=edge_widths,
        alpha=0.50,
        connectionstyle="arc3,rad=0.08",
    )
    nx.draw_networkx_labels(
        graph, positions, labels={node: f"S{index}" for index, node in enumerate(state_nodes)}, font_size=8
    )
    for node in state_nodes:
        plt.text(-0.06, positions[node][1], node.split(": ", 1)[1], ha="right", va="center", fontsize=8)
    for node in action_node_list:
        plt.text(1.31, positions[node][1], node.removeprefix("A: "), ha="left", va="center", fontsize=9)
    if len(edge_labels) <= 8:
        for (source, target), probability in edge_labels.items():
            x1, y1 = positions[source]
            x2, y2 = positions[target]
            plt.text(
                (x1 + x2) / 2,
                (y1 + y2) / 2,
                f"{probability:.2f}",
                fontsize=7,
                color="#333333",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.70, "pad": 0.4},
            )
    plt.xlim(-0.75, 1.75)
    plt.ylim(0, max_y + 1)
    plt.gca().set_aspect("auto")
    plt.title("State-Action Network\nMost frequent training states; edge width = conditional action probability")
    plt.axis("off")
    _finish(path)


def plot_confidence_accuracy(rows: list[dict[str, float | int]], path: str | Path) -> None:
    if not rows:
        return
    centers = [(float(row["bin_lower"]) + float(row["bin_upper"])) / 2 for row in rows]
    accuracy = [float(row["accuracy"]) for row in rows]
    confidence = [float(row["mean_confidence"]) for row in rows]
    counts = [int(row["count"]) for row in rows]

    plt.figure(figsize=(8, 5))
    plt.plot(centers, accuracy, marker="o", label="Observed accuracy")
    plt.plot(centers, confidence, marker="s", label="Mean confidence")
    for x_value, y_value, count in zip(centers, accuracy, counts):
        plt.text(x_value, y_value + 0.02, str(count), ha="center", fontsize=8)
    plt.xlabel("Confidence bin")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.title(f"Confidence Calibration\nTest predictions; n={sum(counts)}; annotations = bin support")
    plt.legend()
    plt.grid(alpha=0.25)
    _finish(path)


def plot_cost_savings(rows: list[dict[str, float | int]], path: str | Path) -> None:
    if not rows:
        return
    thresholds = [float(row["threshold"]) for row in rows]
    reuse = [float(row["reuse_coverage"]) for row in rows]
    recall = [float(row["correct_reuse_recall"]) for row in rows]
    net_savings = [float(row["net_token_savings"]) for row in rows]

    fig, left = plt.subplots(figsize=(8.5, 5.2))
    right = left.twinx()
    left.plot(thresholds, reuse, marker="o", color="#4C78A8", label="Reuse coverage")
    left.plot(thresholds, recall, marker="s", linestyle="--", color="#59636E", label="Correct reuse recall")
    right.plot(thresholds, net_savings, marker="^", linestyle=":", color="#E18B35", label="Net token proxy")
    left.set_xlabel("Confidence threshold")
    left.set_ylabel("Rate")
    right.set_ylabel("Estimated net token savings")
    left.set_ylim(0, 1.05)
    left.grid(alpha=0.25)
    lines, labels = left.get_legend_handles_labels()
    right_lines, right_labels = right.get_legend_handles_labels()
    left.legend(lines + right_lines, labels + right_labels, loc="best")
    plt.title("Single-Step Confidence Gate\nLogged prediction agreement and assumed token-cost proxy")
    _finish(path)


def plot_per_tool_recall(rows: list[dict[str, float | int | str]], path: str | Path) -> None:
    if not rows:
        return
    sorted_rows = sorted(rows, key=lambda row: float(row["recall"]))
    labels = [str(row["tool_type"]) for row in sorted_rows]
    recalls = [float(row["recall"]) for row in sorted_rows]
    supports = [int(row["support"]) for row in sorted_rows]

    height = max(4.5, 0.32 * len(rows))
    plt.figure(figsize=(8.5, height))
    bars = plt.barh(labels, recalls, color="#72B7B2")
    for bar, support in zip(bars, supports):
        plt.text(min(0.98, bar.get_width() + 0.02), bar.get_y() + bar.get_height() / 2, f"n={support}", va="center")
    plt.xlim(0, 1.05)
    plt.xlabel("Recall")
    plt.title(f"Per-Tool Recall\nTest-ranked model; n={sum(supports)}; labels = class support")
    plt.grid(axis="x", alpha=0.25)
    _finish(path)


def plot_dag_workflow_graph(
    model: DAGWorkflowModel,
    path: str | Path,
    min_count: int = 8,
    max_edges: int = 28,
) -> None:
    edges = model.dag_edges(min_count=min_count, top_n=max_edges)
    if not edges:
        plt.figure(figsize=(9, 4))
        plt.text(0.5, 0.5, "No DAG edge exceeds threshold", ha="center", va="center")
        plt.axis("off")
        _finish(path)
        return

    graph = nx.DiGraph()

    def node_id(task_type: str, sequence: tuple[str, ...]) -> str:
        suffix = "TASK PRIOR" if not sequence else " -> ".join(sequence)
        return f"{task_type}\n{suffix}"

    for edge in edges:
        source = node_id(edge.task_type, edge.source)
        target = node_id(edge.task_type, edge.target)
        graph.add_node(source, depth=len(edge.source))
        graph.add_node(target, depth=len(edge.target))
        graph.add_edge(source, target, weight=edge.probability, label=edge.action, count=edge.count)

    levels: dict[int, list[str]] = defaultdict(list)
    for node, data in graph.nodes(data=True):
        levels[int(data["depth"])].append(node)

    positions: dict[str, tuple[float, float]] = {}
    max_level_size = max(len(nodes) for nodes in levels.values())
    for depth in sorted(levels):
        nodes = sorted(levels[depth])
        for index, node in enumerate(nodes):
            if len(nodes) == 1:
                y_value = max_level_size / 2
            else:
                y_value = max_level_size - index * (max_level_size / (len(nodes) - 1))
            positions[node] = (depth, y_value)

    plt.figure(figsize=(14, max(6, 0.55 * max_level_size)))
    widths = [1.0 + 4.5 * graph.edges[edge]["weight"] for edge in graph.edges]
    nx.draw_networkx_nodes(graph, positions, node_color="#59A14F", node_size=780)
    nx.draw_networkx_edges(
        graph,
        positions,
        arrows=True,
        arrowstyle="-|>",
        width=widths,
        alpha=0.52,
        connectionstyle="arc3,rad=0.05",
    )
    nx.draw_networkx_labels(graph, positions, font_size=6.5)
    edge_labels = {
        edge: f"{graph.edges[edge]['label']}\n{graph.edges[edge]['weight']:.2f}"
        for edge in graph.edges
        if graph.edges[edge]["weight"] >= 0.50
    }
    nx.draw_networkx_edge_labels(graph, positions, edge_labels=edge_labels, font_size=6)
    plt.title(f"Action-Prefix Expansion DAG\nTop {len(edges)} training edges with count >= {min_count}; raw edge probabilities")
    plt.axis("off")
    _finish(path)


def plot_dag_reuse_compression(rows: list[dict[str, float | int]], path: str | Path) -> None:
    if not rows:
        return
    thresholds = [float(row["threshold"]) for row in rows]
    precision = [
        float(row["reuse_precision"]) if int(row["proposals"]) else float("nan")
        for row in rows
    ]
    recall = [float(row["correct_step_recall"]) for row in rows]
    compression_gain = [float(row["compression_gain"]) for row in rows]

    plt.figure(figsize=(8.8, 5.2))
    plt.plot(thresholds, precision, marker="o", color="#4C78A8", label="Exact-match precision")
    plt.plot(thresholds, recall, marker="s", linestyle="--", color="#E18B35", label="Correct step coverage")
    plt.plot(thresholds, compression_gain, marker="^", linestyle=":", color="#59636E", label="Compression gain")
    plt.xlabel("Minimum DAG step probability")
    plt.ylabel("Rate")
    plt.ylim(0, 1.05)
    plt.title(f"DAG Proposal Replay\n{int(rows[0]['raw_steps'])} logged steps; precision undefined with no proposals")
    plt.grid(alpha=0.25)
    plt.legend(loc="best")
    _finish(path)


def plot_fusion_vs_cascade_deltas(rows: list[dict[str, float | int]], path: str | Path) -> None:
    """Visualize signed value deltas where positive means fusion is better."""

    if not rows:
        return
    row = rows[0]
    fields = [
        ("delta_accuracy", "Accuracy"),
        ("delta_macro_recall", "Macro recall"),
        ("delta_nll", "NLL"),
        ("delta_brier", "Brier"),
        ("delta_correct_step_recall", "Window coverage"),
        ("delta_compression_gain", "Dictionary gain"),
        ("delta_utility", "Utility"),
    ]
    available = [(field, label) for field, label in fields if field in row]
    if not available:
        return

    metric_items = [(field, label) for field, label in available if field != "delta_utility"]
    utility_items = [(field, label) for field, label in available if field == "delta_utility"]

    if utility_items and metric_items:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), gridspec_kw={"width_ratios": [4, 1]})
    else:
        fig, axis = plt.subplots(figsize=(9.5, 5.2))
        axes = [axis]

    def draw_bars(axis, items: list[tuple[str, str]], ylabel: str) -> None:
        labels = [label for _, label in items]
        values = [float(row[field]) for field, _ in items]
        colors = ["#4C78A8" if value >= 0 else "#E18B35" for value in values]
        bars = axis.bar(labels, values, color=colors)
        axis.axhline(0, color="#333333", linewidth=0.8)
        max_abs = max((abs(value) for value in values), default=1.0) or 1.0
        axis.set_ylim(min(0, min(values)) - 0.20 * max_abs, max(0, max(values)) + 0.20 * max_abs)
        for bar, value in zip(bars, values):
            va = "bottom" if value >= 0 else "top"
            offset = 0.04 * max_abs if value >= 0 else -0.04 * max_abs
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + offset,
                f"{value:+.3f}",
                ha="center",
                va=va,
                fontsize=8,
            )
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", rotation=20)

    if utility_items and metric_items:
        draw_bars(axes[0], metric_items, "Rate/loss improvement")
        draw_bars(axes[1], utility_items, "Step utility")
        axes[0].set_title("Prediction and workflow-rate deltas")
        axes[1].set_title("Utility")
    else:
        draw_bars(axes[0], available, "Fusion minus cascade improvement")
    fig.suptitle("Joint Model Minus Fixed Cascade\nPrediction scores and retrospective workflow proxies")
    _finish(path)


def plot_information_gain(rows: list[dict[str, float | int]], path: str | Path) -> None:
    """Plot empirical entropy and conditional information terms."""

    if not rows:
        return
    row = rows[0]
    fields = [
        ("h_action_given_state", "H(A|S)"),
        ("h_action_given_prefix", "H(A|P)"),
        ("h_action_given_state_prefix", "H(A|S,P)"),
        ("i_action_prefix_given_state", "I(A;P|S)"),
        ("i_action_state_given_prefix", "I(A;S|P)"),
    ]
    labels = [label for field, label in fields if field in row]
    values = [float(row[field]) for field, _ in fields if field in row]
    if not values:
        return

    plt.figure(figsize=(8.8, 5.2))
    colors = ["#4C78A8"] * len(values)
    bars = plt.bar(labels, values, color=colors)
    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    plt.ylabel("Bits")
    plt.ylim(0, max(values) * 1.25 + 0.03)
    plt.title(f"Conditional Entropy and Information\nTraining plug-in estimates; n={int(row['n_examples'])}")
    plt.grid(axis="y", alpha=0.25)
    _finish(path)


def plot_workflow_reuse_comparison(
    cascade_rows: list[dict[str, float | int]],
    fusion_rows: list[dict[str, float | int]],
    path: str | Path,
) -> None:
    """Compare cascade and fusion macro reuse over probability thresholds."""

    if not cascade_rows or not fusion_rows:
        return
    cascade_thresholds = [float(row["threshold"]) for row in cascade_rows]
    fusion_thresholds = [float(row["threshold"]) for row in fusion_rows]
    cascade_recall = [float(row["correct_step_recall"]) for row in cascade_rows]
    fusion_recall = [float(row["correct_step_recall"]) for row in fusion_rows]
    cascade_compression = [float(row["compression_gain"]) for row in cascade_rows]
    fusion_compression = [float(row["compression_gain"]) for row in fusion_rows]

    plt.figure(figsize=(9.2, 5.3))
    plt.plot(cascade_thresholds, cascade_recall, marker="o", color="#4C78A8", label="Cascade step coverage")
    plt.plot(fusion_thresholds, fusion_recall, marker="s", color="#E18B35", label="Joint step coverage")
    plt.plot(
        cascade_thresholds,
        cascade_compression,
        marker="^",
        linestyle="--",
        color="#4C78A8",
        label="Cascade compression gain",
    )
    plt.plot(
        fusion_thresholds,
        fusion_compression,
        marker="v",
        linestyle="--",
        color="#E18B35",
        label="Joint compression gain",
    )
    plt.xlabel("Minimum model step probability")
    plt.ylabel("Rate")
    plt.ylim(0, 1.05)
    plt.title(f"Retrospective Window Coverage and Compression\n{int(cascade_rows[0]['raw_steps'])} logged steps; observed future actions and states")
    plt.grid(alpha=0.25)
    plt.legend(loc="best")
    _finish(path)


def plot_context_stability_scatter(
    rows: list[dict[str, float | int | str]],
    path: str | Path,
) -> None:
    """Show support, confidence, and entropy of stable unified contexts."""

    if not rows:
        return
    support = [float(row["support"]) for row in rows]
    confidence = [float(row["confidence"]) for row in rows]
    entropy = [float(row["entropy"]) for row in rows]
    sizes = [40 + 18 * value for value in support]

    plt.figure(figsize=(8.8, 5.4))
    scatter = plt.scatter(support, confidence, s=sizes, c=entropy, cmap="viridis_r", alpha=0.78)
    plt.colorbar(scatter, label="Action entropy (bits)")
    plt.xlabel("State-prefix support")
    plt.ylabel("Top-action probability")
    plt.ylim(0, 1.05)
    plt.title(f"Joint-Context Support and Confidence\nTop {len(rows)} training contexts; coincident points may overlap")
    plt.grid(alpha=0.25)
    _finish(path)


def plot_subworkflow_candidates(
    candidates: list[SubworkflowCandidate], path: str | Path, top_n: int = 12
) -> None:
    if not candidates:
        plt.figure(figsize=(9, 4))
        plt.text(0.5, 0.5, "No subworkflow candidate exceeds thresholds", ha="center", va="center")
        plt.axis("off")
        _finish(path)
        return
    rows = candidates[:top_n]
    labels = [
        f"{row.task_type}: " + " -> ".join(row.sequence)
        for row in rows
    ]
    values = [row.value_score for row in rows]
    supports = [row.trace_support for row in rows]

    height = max(5.0, 0.48 * len(rows))
    plt.figure(figsize=(11.5, height))
    bars = plt.barh(range(len(rows)), values, color="#8CD17D")
    plt.yticks(range(len(rows)), labels, fontsize=7)
    plt.gca().invert_yaxis()
    for bar, support in zip(bars, supports):
        plt.text(
            bar.get_width() + max(values) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"trace_support={support}",
            va="center",
            fontsize=7,
        )
    plt.xlabel("Reuse value score")
    plt.xlim(0, max(values) * 1.35)
    plt.title("Discovered Subworkflow Candidates\nTraining fragments; heuristic scores, not execution success")
    plt.grid(axis="x", alpha=0.25)
    _finish(path)
