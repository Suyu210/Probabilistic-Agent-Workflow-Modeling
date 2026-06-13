# 基于 Agent 工具调用轨迹的状态转移概率建模与价值验证

生成日期：2026-06-13  
版本：v0.1 项目启动初稿  
适用背景：数学系本科生研究项目 / AI Agent workflow optimization / 定量建模与可视化

## 1. 本次讨论形成的核心判断

本项目方向有研究价值，但范围必须先缩小。

原始想法是：AI Agent 需要编排流程、工具、Prompt、记忆上下文等要素。如果每次任务都重新编排，会消耗大量存储和计算资源。因此，希望通过历史轨迹的提炼、总结和预测，提取公共流程和工具 API，提高灵活性，同时降低计算、存储和规划成本。

经过讨论后，建议项目采用两阶段路线。第一阶段不要直接做完整 Agent 编排系统，也不要一开始做复杂 DAG 图预测，而是先聚焦一个最小、可数学化、可验证的问题：

> 从 Agent 历史工具调用轨迹中学习状态转移概率模型，预测下一步工具调用或可复用子流程，并验证它是否能降低重新规划成本。

这个方向适合数学系本科生，因为它可以用 Markov chain、条件概率估计、HMM、MDP、贝叶斯估计、序列预测、置信度校准和成本敏感决策等方法逐步展开。

第一阶段的目标是验证状态转移概率模型是否有预测价值。第二阶段明确继续使用 DAG 作为核心扩展，把高置信状态转移和高频工具调用片段组织成可复用的流程图结构。

## 2. 建议项目题目

中文题目：

> 基于 Agent 工具调用轨迹的状态转移概率建模与价值验证

英文题目：

> State-Transition Probability Modeling for Tool-Using AI Agent Trajectories

更聚焦的研究表达：

> 用状态转移概率识别 AI Agent 轨迹中的可复用决策状态。

## 3. 最小研究问题

本项目第一阶段只回答四个问题：

1. Agent 工具调用轨迹中是否存在稳定的状态转移模式？
2. 状态转移概率模型能否预测下一步工具调用？
3. 高置信状态是否对应更少失败、更少重规划、更强可复用性？
4. 如果把高置信转移视为 reusable workflow，理论上可以节省多少工具调用、LLM 调用或 token 成本？

不在第一阶段研究的问题：

- 不做完整 Agent 系统。
- 不做复杂多 Agent 编排。
- 不做生产级 Prompt / memory 管理框架。
- 不在第一阶段做完整 DAG 学习；DAG 是已确定的第二阶段工作。
- 不先追求 SOTA，而是先证明数学模型是否有价值。

## 4. 数学建模

将一条 Agent 执行轨迹表示为：

```text
tau = (s_0, a_0, s_1, a_1, ..., s_T)
```

其中：

```text
s_t = 当前状态
a_t = 当前动作 / 工具调用 / API 调用
```

最小概率模型：

```text
P(a | s) = (N(s, a) + alpha) / (sum_a N(s, a) + alpha * |A|)
```

状态转移模型：

```text
P(s_{t+1} | s_t, a_t)
```

成功概率模型：

```text
P(success | s_t, a_t)
```

置信度定义：

```text
conf(s) = max_a P(a | s)
```

成本敏感动作选择：

```text
a* = argmax_a [ P(success | s, a) - lambda * Cost(a) - mu * Risk(a) ]
```

直觉解释：

- 如果某个状态下 `conf(s)` 很高，说明历史上这个状态后面通常会走同一种工具或流程。
- 此时 Agent 可能不需要重新规划，可以直接复用历史工具调用模式。
- 如果 `conf(s)` 很低，则说明状态不确定，需要交给 LLM 重新规划。

## 5. 状态如何定义

第一版状态不要设计得太复杂。建议从离散状态开始：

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

字段含义：

| 字段 | 含义 |
|---|---|
| `task_type` | 当前任务类型，例如 search、booking、code、customer-service |
| `current_phase` | 当前阶段，例如 planning、retrieval、tool_calling、verification、finalization |
| `previous_tool_type` | 上一步工具类别 |
| `error_flag` | 上一步是否失败 |
| `evidence_flag` | 是否已经获得关键证据或关键中间结果 |
| `budget_bucket` | 剩余 token / 步数 / 时间预算区间 |

核心难点：

- 状态太粗，预测没有信息。
- 状态太细，样本会稀疏。
- 第一版应从可解释的手工状态抽象开始，再考虑自动状态聚类。

## 6. 最小实验设计

第一阶段只做离线实验，不跑完整真实 Agent。

实验流程：

```text
开源 Agent 轨迹 / 工具调用数据
-> 轨迹清洗
-> 状态抽象
-> 训练 / 测试划分
-> 估计转移概率
-> 预测 next action
-> 评估准确率、置信度、成本节省
```

建议 baseline：

| Baseline | 描述 |
|---|---|
| Majority baseline | 总是预测训练集中最常见工具 |
| Bigram action model | 只根据上一步动作预测下一步动作 |
| First-order Markov | 使用 `P(a_t | s_t)` |
| Second-order Markov | 使用 `P(a_t | s_t, s_{t-1})` 或最近两步历史 |
| HMM / latent state model | 引入隐状态，处理状态不可完全观测的问题 |
| Your model | 状态转移概率 + 置信度门控 + 成本敏感选择 |

## 7. 评价指标

预测能力：

| 指标 | 用途 |
|---|---|
| Next-action accuracy | 下一步工具预测准确率 |
| Top-k accuracy | 正确工具是否出现在前 k 个预测中 |
| Negative log likelihood | 概率预测质量 |
| Brier score | 概率校准质量 |
| Calibration curve | 预测置信度是否可信 |

效率价值：

| 指标 | 用途 |
|---|---|
| Average tool steps saved | 理论上节省的工具调用步数 |
| LLM calls reduced | 可减少的 LLM 规划调用次数 |
| Token cost reduction | 理论 token 成本降低 |
| Latency reduction | 理论延迟降低 |
| Replanning avoided | 避免重新规划的比例 |

任务效果：

| 指标 | 用途 |
|---|---|
| Success rate | 任务完成率 |
| Failure rate under reuse | 复用高置信流程时的失败率 |
| Confidence threshold tradeoff | 不同置信度阈值下的成功率与成本权衡 |

## 8. 可视化方案

本项目非常适合定量可视化。第一版建议做 4 张主图：

1. 状态转移热力图  
   展示不同状态到不同工具/动作的转移概率。

2. 转移概率网络图  
   节点表示状态或工具，边表示高概率转移。

3. 置信度 vs 准确率曲线  
   验证高置信状态是否真的更容易预测。

4. 成本节省曲线  
   展示不同置信度阈值下，可跳过多少重新规划步骤。

可选扩展图：

- Sankey 图：展示任务流从 planning 到 tool calling 到 verification 的流向。
- Pareto 图：比较成功率与成本节省之间的 tradeoff。
- 状态熵 vs 失败率图：证明高不确定状态更容易失败。
- 子流程复用图：展示高频工具调用片段如何被压缩成 workflow。

## 9. 推荐公开数据集 / 测试集

第一阶段优先选择小而可控的数据，不要同时使用太多 benchmark。

### 第一优先级：AppWorld

链接：[AppWorld](https://appworld.dev/)  
代码：[StonyBrookNLP/appworld](https://github.com/StonyBrookNLP/appworld)

特点：

- 包含 9 个日常 app。
- 提供 457 个 API。
- 有复杂自主 Agent 任务。
- 有 programmatic evaluation 和状态检查。

适合原因：

- 非常贴近“工具调用轨迹 -> 状态变化 -> 任务成功”的研究目标。
- 比纯 function calling 更像真实 Agent workflow。

### 第二优先级：BFCL

链接：[Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html)

特点：

- 评估 LLM function calling / tool calling 能力。
- 数据相对干净，适合做工具预测 baseline。

适合原因：

- 可以作为第一版 next-tool prediction 的简单数据来源。
- 比完整 Agent benchmark 更容易启动。

### 第三优先级：ToolBench

链接：[OpenBMB/ToolBench](https://github.com/OpenBMB/ToolBench)

特点：

- 面向 LLM tool learning 的开源平台。
- 适合研究工具选择与调用序列。

适合原因：

- 数据量和工具类型更丰富。
- 可以作为第二阶段扩展。

### 后续扩展数据集

| 数据集 | 链接 | 适合用途 |
|---|---|---|
| Mind2Web | https://osu-nlp-group.github.io/Mind2Web/ | Web agent action traces |
| tau-bench / tau3-bench | https://github.com/sierra-research/tau-bench | 客服、航空、零售、银行等真实业务型工具 Agent |
| WorkArena | https://github.com/ServiceNow/workarena | 企业知识工作流 Agent |
| BrowserGym / AgentLab | https://github.com/ServiceNow/BrowserGym | Web agent benchmark 与 trace 分析 |
| OSWorld | https://os-world.github.io/ | 复杂桌面/网页/文件操作 Agent，适合后期扩展 |

## 10. 相关工作锚点

本项目不是凭空提出的。已有工作说明 Agent workflow、工具调用轨迹和流程记忆确实是当前研究热点。

### Agent Workflow Memory

链接：[Agent Workflow Memory](https://arxiv.org/abs/2409.07429)  
代码：[zorazrw/agent-workflow-memory](https://github.com/zorazrw/agent-workflow-memory)

核心关联：

- AWM 从历史经验中归纳可复用 workflow。
- 它证明 workflow memory 可以提升 web agent 表现，并减少成功任务所需步骤。
- 本项目可以把 AWM 的文本 workflow 归纳问题，转化为更数学化的状态转移概率问题。

### Workflow Optimization for LLM Agents

链接：[A Survey of Workflow Optimization for LLM Agents](https://arxiv.org/abs/2603.22386)

核心关联：

- Agent workflow 可以被视为包含 LLM 调用、工具、检索、记忆、验证的计算图。
- 这支持本项目把 Agent 执行过程抽象成状态、动作和转移概率。

### Process Mining

核心关联：

- 传统 process mining 从 event logs 中发现流程模型。
- Agent 工具调用轨迹本质上也是一种事件日志。
- 因此，可以借鉴 process mining 的思想，把 Agent 历史轨迹转化为流程模型、概率模型和可视化图。

## 11. 项目最小闭环

第一版项目只需要证明：

```text
状态转移概率不是随机噪声；
高置信状态可以被可靠预测；
这些高置信状态对应可复用流程；
理论上可以减少 LLM 调用或规划步骤。
```

最小交付物：

1. 一个清洗后的 Agent 工具调用轨迹数据集。
2. 一个状态抽象规则。
3. 一个状态转移概率估计模型。
4. 一组 baseline 对比。
5. 四张核心可视化图。
6. 一个简短实验报告。

## 12. 建议技术栈

数据处理：

- Python
- pandas
- numpy

建模：

- scikit-learn
- hmmlearn，可选
- networkx

可视化：

- matplotlib
- seaborn
- plotly
- networkx / pyvis

实验管理：

- Jupyter Notebook
- CSV / JSONL trajectory files
- Markdown research log

## 13. 建议目录结构

```text
agent-state-transition/
  README.md
  data/
    raw/
    processed/
  notebooks/
    01_data_exploration.ipynb
    02_state_abstraction.ipynb
    03_transition_model.ipynb
    04_visualization.ipynb
  src/
    load_data.py
    state_abstraction.py
    transition_model.py
    evaluation.py
    visualization.py
  outputs/
    figures/
    tables/
    report.md
  references/
    literature_notes.md
```

## 14. 四周最小推进计划

### 第 1 周：数据和状态定义

- 选定一个主数据集，建议 AppWorld 或 BFCL。
- 抽取工具调用序列。
- 定义第一版状态字段。
- 输出数据概览表。

### 第 2 周：概率模型

- 实现 majority baseline。
- 实现 bigram baseline。
- 实现一阶状态转移模型。
- 计算 next-action accuracy、top-k accuracy、NLL。

### 第 3 周：价值验证

- 定义置信度 `conf(s)`。
- 按置信度分桶评估准确率。
- 估计可节省的规划调用比例。
- 画出置信度-准确率和成本节省曲线。

### 第 4 周：可视化和报告

- 画状态转移热力图。
- 画转移概率网络图。
- 写实验结论。
- 明确下一阶段如何扩展到 DAG 子流程。

## 15. 后续扩展方向

如果第一阶段结果成立，下一阶段将明确转向 DAG 子流程建模：

1. 从高概率连续转移中抽取 reusable subworkflow。
2. 把状态转移图压缩成 DAG。
3. 加入资源约束，研究 token、latency、storage 的多目标优化。
4. 与 LLM planner 结合，做 confidence-gated replanning。
5. 扩展到分层存储资源分配、应用驱动资源编排等更一般问题。

## 16. 下一阶段 DAG 工作计划

第一阶段的状态转移概率模型回答的是：

```text
在当前状态下，下一步最可能调用什么工具？
```

第二阶段的 DAG 模型要回答的是：

```text
多个高概率状态转移能否组成可复用、可压缩、可调度的子流程？
```

因此，DAG 不作为第一阶段的复杂目标，而是作为第一阶段结果的自然延伸。具体路线如下：

1. 从状态转移矩阵中筛选高概率边：

```text
E_high = { (s_i, a, s_j) | P(s_j | s_i, a) >= theta }
```

2. 将连续高概率转移合并成候选子流程：

```text
s_0 -> a_0 -> s_1 -> a_1 -> s_2 -> ... -> s_k
```

3. 将循环、重复和失败回退路径压缩或剪枝，得到近似 DAG：

```text
G_sub = (V, E)
```

4. 对每个候选 DAG 子流程计算价值：

```text
value(G_sub) = reuse_rate * saved_cost - failure_penalty
```

5. 用 DAG 表示可复用 workflow，并进一步研究：

- 哪些子流程值得缓存？
- 哪些 DAG 可以被编译成组合工具或 meta-tool？
- 哪些 DAG 在不同任务类型之间可以迁移？
- 如何在成功率、成本和灵活性之间做权衡？

第二阶段的核心产出可以是：

- 状态转移图到 DAG 子流程的抽取算法。
- DAG 子流程的可视化。
- DAG 复用率和成本节省评估。
- 从 Agent workflow 到资源编排问题的数学推广。

## 17. 当前项目定位总结

最终建议是：

> 先做数学方法及其价值验证，不急着做完整系统。

本项目最小版本的价值不在于立刻做出最强 Agent，而在于证明：

- Agent 历史轨迹可以被概率建模。
- 状态转移规律可以被学习。
- 高置信状态可以用于流程复用。
- 这种复用有潜在的成本节省价值。

这条路线范围小、数学清楚、数据可找、图表好做，并且已经明确把 DAG 作为下一阶段工作的主线，为后续资源编排和分层存储研究打基础。
