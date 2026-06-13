# 基于 Agent 工具调用轨迹的状态转移概率建模与价值验证

生成日期：2026-06-13  
项目状态：Stage 1 可复现实验闭环已完成  
核心目标：以准确率、召回率和置信度门控价值验证为主，判断状态转移概率模型是否值得扩展到 DAG workflow 复用。

## 1. 项目摘要

本项目研究 AI Agent 在执行任务时留下的工具调用轨迹。一个 Agent 往往会经历 planning、retrieval、tool calling、verification、finalization 等阶段，并调用搜索、浏览、代码编辑、测试、API 更新、结果绘图等工具。如果每个任务都完全重新规划，系统会消耗额外的 LLM 调用、token、延迟和存储资源。

第一阶段不直接构建完整 Agent 编排系统，而是把问题缩小为一个可数学建模、可测试、可可视化的离线实验：

> 从历史工具调用轨迹中学习状态到下一步工具的概率分布，评估模型是否能以较高准确率和召回率预测 next action，并判断高置信状态是否可以作为可复用 workflow 的候选入口。

本仓库已实现：

- 轨迹数据 schema 和通用 JSONL/CSV 读取。
- 离散状态抽象。
- majority、bigram、state Markov、second-order state baseline。
- accuracy、macro recall、per-tool recall、top-k accuracy、NLL、Brier score。
- confidence-gated workflow reuse 曲线。
- 五张核心可视化图。
- 单元测试和完整 CLI 实验脚本。

## 2. 背景和领域调研

### 2.1 Agent workflow memory

Agent Workflow Memory (AWM) 说明，Agent 可以从历史经验中归纳可复用 workflow，并在未来任务中调用这些 workflow 以提升表现、减少成功任务所需步骤。AWM 的思路直接支持本项目的动机：历史轨迹不是一次性日志，而可能包含可复用的流程规律。

本项目与 AWM 的区别是：AWM 更偏 workflow 归纳和使用；本项目先做概率建模，回答更小的问题：状态转移是否可预测、预测是否可靠、可靠状态是否有复用价值。

### 2.2 Agent workflow optimization

2026 年 workflow optimization survey 将 LLM agent workflow 描述为由 LLM 调用、检索、工具使用、代码执行、记忆更新和验证组成的 agentic computation graph。它区分 reusable templates、runtime graphs 和 execution traces。本项目第一阶段研究 execution traces，第二阶段再把高概率连续转移压缩成 DAG 子流程。

### 2.3 Process mining

传统 process mining 从 event logs 中发现流程模型、检查流程一致性、分析瓶颈。Agent 工具调用轨迹本质上也是事件日志：

```text
case_id = trace_id
activity = tool_type
timestamp/order = step_index
attributes = task_type, phase, status, budget, evidence
```

因此，状态转移热力图、转移网络图和高频路径抽取都是合理的分析方法。

### 2.4 公共数据源

第一阶段代码使用内置合成轨迹完成闭环验证。正式研究可以替换为：

- AppWorld：9 个日常 app、457 个 API、750 个 agent tasks，适合复杂 API agent 轨迹。
- BFCL：函数/工具调用 leaderboard，适合较干净的 next-tool prediction。
- ToolBench：工具学习数据和平台，适合扩展到更丰富的工具类型。

## 3. 研究问题

主问题：

> Agent 工具调用轨迹中的状态转移概率模型，能否用较高准确率和召回率预测下一步工具，并识别可复用 workflow 的高置信状态？

子问题：

1. 状态模型是否优于 majority 和 bigram baseline？
2. accuracy 提升是否同时伴随 macro recall 提升？
3. 哪些工具类别召回率低，说明状态定义不足或样本稀疏？
4. 置信度阈值升高时，reuse coverage、gated accuracy、correct reuse recall 和 net token savings 如何变化？
5. 哪些高置信状态转移适合进入第二阶段 DAG 抽取？

## 4. 问题域到数学映射

一条 Agent 轨迹表示为：

```text
tau_i = (e_0, e_1, ..., e_T)
```

每个事件：

```text
e_t = (trace_id, step_index, task_type, phase, tool_type, status, evidence, budget, cost)
```

第一版离散状态：

```text
s_t = (
  task_type,
  current_phase,
  previous_tool_type,
  error_flag,
  evidence_flag,
  budget_bucket
)
```

监督学习样本：

```text
x_t = s_t
y_t = a_t
```

其中 `a_t` 是当前工具类型。

一阶状态模型：

```text
P(a | s) = (N(s, a) + alpha) / (sum_a N(s, a) + alpha * |A|)
```

置信度：

```text
conf(s) = max_a P(a | s)
```

置信度门控复用规则：

```text
if conf(s_t) >= theta:
    reuse predicted workflow/tool
else:
    ask LLM planner to replan
```

## 5. 核心指标

### 5.1 Accuracy

```text
accuracy = correct_predictions / all_predictions
```

它衡量总体 next-action 命中率。

### 5.2 Recall

单类工具召回率：

```text
recall_c = TP_c / (TP_c + FN_c)
```

宏平均召回率：

```text
macro_recall = average_c(recall_c)
```

召回率是核心目标之一，因为工具分布通常不均衡。如果只看 accuracy，模型可能过度预测常见工具；macro/per-tool recall 能暴露 verification、recovery、update 等低频但关键工具是否被忽略。

### 5.3 概率质量

NLL 衡量真实类别获得的概率是否足够高：

```text
NLL = -(1/N) * sum_i log P(y_i | s_i)
```

Brier score 衡量概率分布与 one-hot 真实标签之间的平方误差：

```text
Brier = (1/N) * sum_i sum_c (p_i,c - 1[y_i=c])^2
```

### 5.4 复用价值

```text
reuse_coverage(theta) = reused_examples / all_examples
gated_accuracy(theta) = correct_reuse / reused_examples
correct_reuse_recall(theta) = correct_reuse / all_examples
false_reuse_rate(theta) = wrong_reuse / reused_examples
net_savings = reused_examples * C_plan - wrong_reuse * C_wrong
```

其中 `correct_reuse_recall` 是本项目新增强调的指标：它衡量在门控策略下真正被正确复用的样本比例，防止模型通过“少复用”获得虚高 accuracy。

## 6. 需求和规格

### 6.1 功能需求

| ID | 内容 |
|---|---|
| FR-1 | 支持 JSONL/CSV 工具轨迹读取 |
| FR-2 | 将事件转换为离散状态 |
| FR-3 | 训练 baseline 和 Markov-style 模型 |
| FR-4 | 输出 accuracy、macro recall、per-tool recall |
| FR-5 | 输出概率质量指标 NLL、Brier score |
| FR-6 | 输出 confidence threshold reuse 曲线 |
| FR-7 | 生成热力图、网络图、校准图、成本曲线、召回率图 |
| FR-8 | 生成 Markdown 实验报告 |
| FR-9 | 提供 pytest 测试 |

### 6.2 输入规格

必需字段：

```text
trace_id, step_index, task_type, phase, tool_name, tool_type
```

可选字段：

```text
status, evidence_obtained, budget_remaining, cost_tokens, latency_ms, metadata
```

### 6.3 输出规格

表格输出：

- `outputs/tables/metrics.csv`
- `outputs/tables/per_tool_recall.csv`
- `outputs/tables/threshold_curve.csv`
- `outputs/tables/calibration_bins.csv`
- `outputs/tables/confusion_table.csv`
- `outputs/tables/predictions.csv`

图表输出：

- `outputs/figures/state_action_heatmap.png`
- `outputs/figures/transition_network.png`
- `outputs/figures/confidence_accuracy.png`
- `outputs/figures/cost_savings.png`
- `outputs/figures/per_tool_recall.png`

## 7. 架构设计

```text
raw trajectories
  -> load_data.py
  -> state_abstraction.py
  -> models.py
  -> evaluation.py
  -> visualization.py
  -> outputs/report.md
```

模块划分：

| 模块 | 作用 |
|---|---|
| `schema.py` | 定义 Event、State、Example、Prediction |
| `load_data.py` | 读取 JSONL/CSV 并标准化 |
| `state_abstraction.py` | 构造离散状态 |
| `models.py` | 概率模型与 baseline |
| `evaluation.py` | accuracy、recall、NLL、Brier、阈值曲线 |
| `visualization.py` | 生成图表 |
| `sample_data.py` | 合成轨迹样例 |
| `experiment.py` | 实验编排 |
| `cli.py` | 命令行入口 |

## 8. 本次实验结果

运行命令：

```powershell
python -m agent_flow_miner.cli run
```

数据：

- 事件数：1713
- 训练样本：1199
- 测试样本：514
- 数据来源：内置合成轨迹样例

模型对比：

| Model | Accuracy | Macro Recall | Top-k Accuracy | NLL | Brier |
|---|---:|---:|---:|---:|---:|
| majority | 0.163 | 0.053 | 0.368 | 2.771 | 0.923 |
| bigram_previous_tool | 0.749 | 0.703 | 0.907 | 0.878 | 0.349 |
| state_markov | 0.959 | 0.969 | 0.979 | 0.417 | 0.124 |
| second_order_state | 0.957 | 0.969 | 0.977 | 0.474 | 0.148 |

当前最佳模型按 `(macro_recall, accuracy)` 选择，为 `state_markov`。

解释：

- majority baseline 几乎只学到常见动作，macro recall 很低。
- bigram 表明 previous_tool_type 已经提供大量信息。
- 加入 task_type、phase、error/evidence/budget 后，state_markov 在合成样例上显著提升 accuracy 和 macro recall。
- second-order 在本样例上没有超过一阶状态模型，说明第一版状态已经吸收了主要短期上下文。

最低召回率工具：

- `browse`: 0.895
- `edit_code`: 0.912
- `run_tests`: 0.914
- `planner`: 0.917

这些类别是后续优化状态抽象的重点。

置信度门控：

- 净 token savings 最高阈值：0.20
- reuse coverage：0.940
- correct reuse recall：0.930
- gated accuracy：0.990
- net token savings：567600

这说明在当前样例和成本假设下，适度门控比过高阈值更好。阈值过高虽然降低错误复用，但会损失大量正确复用机会，也就是 recall 下降。

## 9. 测试

运行命令：

```powershell
python -m pytest -q
```

结果：

```text
8 passed
```

覆盖内容：

- budget bucket 边界。
- previous tool / previous error 状态抽象。
- state-specific probability distribution。
- majority baseline smoothing。
- accuracy 和 macro recall 计算。
- threshold curve 的 recall 行为。
- 端到端实验 smoke test。

## 10. 可视化结果

已生成五张图：

1. 状态-动作概率热力图：`outputs/figures/state_action_heatmap.png`
2. 高概率状态-动作网络图：`outputs/figures/transition_network.png`
3. 置信度-准确率校准曲线：`outputs/figures/confidence_accuracy.png`
4. 置信度门控下召回率和成本节省曲线：`outputs/figures/cost_savings.png`
5. 每类工具召回率图：`outputs/figures/per_tool_recall.png`

这些图分别回答：

- 哪些状态强烈指向哪些动作？
- 高概率转移是否形成可解释结构？
- 置信度是否与实际准确率一致？
- 复用阈值如何影响 recall 和 savings？
- 哪些工具类别被模型漏掉？

## 11. 局限性

1. 当前结果来自合成轨迹，不能当作真实 benchmark 结论。
2. 状态抽象是手工设计，尚未比较不同粒度。
3. 成本节省是假设模型，未接入真实 LLM token/latency 日志。
4. 没有实现 HMM 或神经序列模型。
5. 没有实现 DAG 子流程抽取；这属于第二阶段。

## 12. 第二阶段 DAG 路线

如果真实数据上仍能保持相对 baseline 的 accuracy 和 recall 优势，下一步可以抽取高概率连续转移：

```text
E_high = { (s_i, a, s_j) | P(s_j | s_i, a) >= theta }
```

并合成候选子流程：

```text
s_0 -> a_0 -> s_1 -> a_1 -> ... -> s_k
```

然后计算：

```text
value(G_sub) = reuse_rate * saved_cost - failure_penalty
```

第二阶段产出：

- 高置信路径挖掘。
- DAG 压缩和可视化。
- workflow 缓存价值评估。
- 与 LLM planner 的 confidence-gated replanning 接口。

## 13. 结论

本项目第一阶段已经完成最小闭环：轨迹数据、状态抽象、概率模型、accuracy/recall 评估、置信度门控、成本估计、图表和测试。当前结果说明，在可控样例中，状态转移概率模型明显优于 majority 和 bigram baseline，且 macro recall 表现良好。

真正的研究结论还需要在 AppWorld、BFCL 或 ToolBench 等公开数据集上复验。但从项目论证、数学映射和工程闭环看，这个方向是值得继续推进的。

## 14. 增量更新：DAG 图模型

本节是增量索引，不重写前文结论。DAG 图模型已作为第五个预测方法加入，原有 baseline 方案保持不变：

- `majority`
- `bigram_previous_tool`
- `state_markov`
- `second_order_state`

新增方法：

- `dag_workflow_graph`

增量文档：

- `docs/research_iteration_process_record.md`
- `docs/increments/2026-06-13-dag-graph-model-design.md`
- `docs/increments/2026-06-13-dag-graph-e2e-results.md`
- `outputs/increments/dag_model_report.md`

当前结果显示：DAG 图模型强于 `bigram_previous_tool`，但弱于 `state_markov`。因此它适合作为第二阶段 workflow 顺序结构建模方法，而不是替代第一阶段状态转移模型。
