# AgentFlowMiner 实验报告

## 摘要

本次运行使用内置合成轨迹样例，用于验证代码闭环；正式论文实验应替换为 AppWorld、BFCL 或 ToolBench 等公开轨迹。
共读取 `1713` 条事件，构造训练样本 `1199` 条、测试样本 `514` 条。
当前主模型为 `state_conditioned_workflow_graph`，测试集 accuracy = `0.963`，macro recall = `0.976`。
准确率与召回率被作为核心目标：accuracy 衡量整体 next-tool 预测命中率，macro recall 衡量各工具类别是否被均衡找回。

## 模型对比

| Model | Accuracy | Macro Recall | Top-k Accuracy | NLL | Brier | Mean Confidence |
|---|---:|---:|---:|---:|---:|---:|
| majority | 0.163 | 0.053 | 0.368 | 2.771 | 0.923 | 0.154 |
| bigram_previous_tool | 0.749 | 0.703 | 0.907 | 0.878 | 0.349 | 0.584 |
| state_markov | 0.959 | 0.969 | 0.979 | 0.417 | 0.124 | 0.735 |
| second_order_state | 0.957 | 0.969 | 0.977 | 0.474 | 0.148 | 0.710 |
| dag_workflow_graph | 0.868 | 0.927 | 0.967 | 0.797 | 0.302 | 0.633 |
| cascade_state_dag | 0.944 | 0.955 | 0.986 | 0.531 | 0.175 | 0.681 |
| state_conditioned_workflow_graph | 0.963 | 0.976 | 0.988 | 0.481 | 0.151 | 0.688 |

## 置信度门控价值

在当前 token 成本假设下，净节省最高的阈值是 `0.00`，reuse coverage = `1.000`，correct reuse recall = `0.963`，net token savings = `571200`。

解释：阈值越高，错误复用风险通常越低，但可复用机会的召回率也会下降。因此本项目不只报告节省成本，还同时报告 recall，避免把模型调成“只在极少数简单状态上工作”。

## 图表索引

- `outputs/figures/state_action_heatmap.png`: 状态到动作的概率热力图
- `outputs/figures/transition_network.png`: 高概率状态-动作网络图
- `outputs/figures/confidence_accuracy.png`: 置信度与准确率校准曲线
- `outputs/figures/cost_savings.png`: 置信度门控下的召回率和成本节省曲线
- `outputs/figures/per_tool_recall.png`: 每类工具召回率
- `outputs/figures/dag_workflow_graph.png`: DAG 动作前缀工作流图
- `outputs/figures/fusion_vs_cascade_value.png`: 统一概率图模型相对级联方案的收益
- `outputs/figures/unified_information_gain.png`: 状态-前缀联合空间的信息增益
- `outputs/figures/fusion_cascade_reuse_comparison.png`: 融合与级联 workflow 复用/压缩对比
- `outputs/figures/unified_context_stability.png`: 统一模型稳定上下文散点图

## 下一步

1. 将 `data/raw/sample_agent_traces.jsonl` 替换为公开数据集导出的真实工具调用轨迹。
2. 比较不同状态抽象粒度对 accuracy 和 recall 的影响。
3. 用统一概率图模型继续扩大 workflow 复用、流程压缩、子流程发现的真实 benchmark。
