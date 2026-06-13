# 科研迭代过程档案：从需求到模型、验证与再抽象

日期：2026-06-13  
项目：AgentFlowMiner  
定位：这是独立的科研过程记录，不是单纯的代码说明，也不是单次实验报告。

## 1. 这份文档的意义

本项目最重要的资产不只是最后得到的模型或图表，而是一个真实的科研思考过程：

```text
需求识别 -> 思路收敛 -> 数学建模 -> 工程实现 -> 实验验证 -> 发现问题 -> 重新抽象 -> 下一轮设计
```

这份文档记录的是这个循环如何真实发生。它证明我不是只停留在想法层面，而是把一个模糊的研究方向推进到了：

- 明确问题边界；
- 可解释数学模型；
- 可运行代码；
- baseline 对比；
- accuracy / recall 等核心指标；
- 可视化结果；
- 失败与不足分析；
- 新一轮更深层模型构想。

因此，它可以作为我的科研过程资产，也可以作为之后写 proposal、阶段报告、论文方法章节或答辩材料的基础。

## 2. 原始需求：从宽泛 Agent 编排问题开始

最初的问题意识是：

> AI Agent 执行任务时需要编排流程、工具、Prompt、记忆、上下文和验证步骤。如果每次任务都重新规划，可能造成大量 token、时间、存储和计算浪费。是否可以从历史轨迹中学习可复用流程？

这个问题很大，直接做完整 Agent orchestration system 会过于复杂。因此第一轮研究判断是：

```text
不要先做完整系统；
不要先做复杂多 Agent 编排；
不要先追求 SOTA；
先找一个可数学化、可验证、可解释的最小问题。
```

于是项目被收敛为：

> 从 Agent 历史工具调用轨迹中学习状态转移概率模型，预测下一步工具调用，并验证高置信状态是否具有流程复用价值。

这一步的科研意义是：把“系统工程问题”转化为“可建模的数学问题”。

## 3. 第一轮抽象：状态转移概率模型

### 3.1 问题形式化

一条 Agent 轨迹被表示为：

```text
tau = (s_0, a_0, s_1, a_1, ..., s_T)
```

其中：

```text
s_t = 当前状态
a_t = 当前动作 / 工具调用
```

第一版核心模型：

```text
P(a_t | s_t)
```

状态被定义为可解释的离散元组：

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

这里的关键判断是：Agent 行为不是只由上一动作决定，而是由“当前任务语境中的决策状态”决定。

### 3.2 第一性原理

状态转移模型的第一性核心是：

> 相同或相似状态下，Agent 的下一步局部决策具有统计稳定性。

数学上就是：

```text
P(a | s)
```

如果某个状态下动作分布高度集中，则说明这个位置可以预测，也可能不需要重新规划。

稳定性可以用：

```text
conf(s) = max_a P(a | s)
```

或熵：

```text
H(A | S=s) = - sum_a P(a | s) log P(a | s)
```

来衡量。

## 4. 第一轮工程实现

为了让研究不是停留在文字层面，我实现了一个可运行的 Python 项目：

| 模块 | 作用 |
|---|---|
| `schema.py` | 定义 Event、State、Example、Prediction |
| `load_data.py` | 读取 JSONL / CSV 轨迹 |
| `state_abstraction.py` | 抽象离散状态 |
| `models.py` | 实现 baseline 和 Markov 模型 |
| `evaluation.py` | 计算 accuracy、recall、NLL、Brier 等指标 |
| `visualization.py` | 生成图表 |
| `experiment.py` | 串起 E2E 实验 |
| `tests/` | 验证核心逻辑 |

最小闭环命令：

```powershell
python -m pytest -q
python -m agent_flow_miner.cli run
```

这一步的科研意义是：让模型有可复现实验，而不是只停留在概念图。

## 5. 指标修正：把准确率和召回率设为核心目标

在第一轮评估设计中，我进一步明确：

> 不能只看 accuracy，必须把 recall 作为核心目标之一。

原因是工具调用分布通常不均衡。如果模型只预测高频工具，accuracy 可能看起来还可以，但 verification、recovery、update 等关键低频工具会被忽略。

因此核心指标被设为：

```text
accuracy
macro_recall
per_tool_recall
top_k_accuracy
NLL
Brier score
```

这一步的科研意义是：指标选择本身也是研究设计的一部分。它决定模型优化方向是否真实回答了研究问题。

## 6. 第一轮实验结果

在合成轨迹样例上的结果：

| Model | Accuracy | Macro Recall |
|---|---:|---:|
| `majority` | 0.163 | 0.053 |
| `bigram_previous_tool` | 0.749 | 0.703 |
| `state_markov` | 0.959 | 0.969 |
| `second_order_state` | 0.957 | 0.969 |

第一轮结论：

1. `majority` 很弱，说明问题不是靠猜最高频工具就能解决。
2. `bigram_previous_tool` 已经有明显预测力，说明动作序列存在结构。
3. `state_markov` 明显更强，说明加入任务阶段、错误、证据、预算等状态信息后，预测能力大幅提升。
4. `second_order_state` 没有超过一阶状态模型，说明第一版状态元组已经吸收了主要上下文。

这一步的科研意义是：从数据上验证了“状态条件下的局部决策稳定性”。

## 7. 第一轮发现的问题

第一轮结果虽然好，但暴露出一个更深的问题：

```text
预测下一步动作、判断当前位置是否稳定、发现稳定后的可复用流程，
这三件事其实高度相关。
```

如果用两个完全独立方法：

```text
state_markov 负责预测和稳定性；
DAG 负责流程复用；
```

就可能造成割裂：

- 状态模型认为某处稳定，但 DAG 找到的路径不一定匹配这个状态。
- DAG 找到高频路径，但不知道这条路径是否处在正确的任务状态。
- 单独 next-action prediction 无法自然说明“复用哪一段流程”。

因此需要第二轮抽象。

## 8. 第二轮尝试：DAG 图模型

### 8.1 新需求

为了研究 workflow 复用，我新增了 DAG 图模型，但保持原有 baseline 不变。

DAG 模型的问题是：

```text
当前已经走过某个动作前缀，下一步通常如何继续？
```

它建模的是：

```text
P(a_t | action_prefix)
```

而不是：

```text
P(a_t | state)
```

### 8.2 DAG 的第一性原理

DAG 的核心不是局部状态决策，而是：

> 重复出现的动作序列具有可压缩性，可以被抽象为可复用 workflow。

所以 DAG 更适合回答：

```text
哪些连续工具调用片段可以复用？
哪些路径可以压缩成 workflow template？
哪些高频路径可以缓存成 meta-tool？
```

### 8.3 DAG 实验结果

新增 DAG 后结果为：

| Model | Accuracy | Macro Recall |
|---|---:|---:|
| `bigram_previous_tool` | 0.749 | 0.703 |
| `dag_workflow_graph` | 0.868 | 0.927 |
| `state_markov` | 0.959 | 0.969 |

第二轮结论：

1. DAG 明显强于 bigram，说明多步 workflow 前缀确实比单步动作更有信息。
2. DAG 弱于 state_markov，说明动作路径本身不够，还需要状态上下文。
3. DAG 在 next-tool prediction 上不是最强，但它更适合 workflow structure mining。

这一步的科研意义是：通过实验明确了 DAG 的真实位置，而不是凭直觉说它有用或没用。

## 9. 第二轮发现的问题：两个方法不应割裂

经过 DAG 实验后，新的问题变得更清楚：

```text
下一步动作预测
当前位置稳定性判断
稳定后流程复用
```

这三者本质上不是独立任务，而是同一个决策过程的三个层次。

如果把它们割裂成两个模型：

```text
state_markov + DAG
```

虽然可以工作，但不是最优的研究抽象。

更合理的方向是统一模型：

```text
State-Conditioned Probabilistic Workflow Graph
```

即：

```text
状态条件概率工作流图
```

## 10. 第三轮抽象：融合模型的数学理解

定义增强状态：

```text
z_t = (s_t, p_t)
```

其中：

```text
s_t = 当前状态
p_t = 当前 workflow 前缀 / 动作历史片段
```

于是：

```text
Z = S × P
```

在增强状态空间上学习：

```text
P(a_t | z_t) = P(a_t | s_t, p_t)
```

这比两个独立模型更统一：

```text
state_markov: P(a | s)
DAG: P(a | p)
fusion: P(a | s, p)
```

### 10.1 下一步预测

下一步工具预测：

```text
a* = argmax_a P(a | z)
```

### 10.2 稳定性判断

稳定性可以定义为：

```text
conf(z) = max_a P(a | z)
```

或：

```text
H(A | Z=z) = - sum_a P(a | z) log P(a | z)
```

低熵、高置信度、高 margin 代表稳定。

### 10.3 子流程发现

如果连续多个增强状态都满足：

```text
P(a_i | z_i) >= theta
```

则得到高置信路径：

```text
pi = (z_0, a_0, z_1, a_1, ..., z_k)
```

这条路径就是 reusable workflow candidate。

### 10.4 复用价值函数

可复用流程不只是高频，还要有价值：

```text
Value(pi)
= reuse_rate(pi) * saved_cost(pi)
- failure_penalty(pi)
- complexity_penalty(pi)
```

更具体地：

```text
Value(pi)
= N(pi) * C_plan * len(pi)
- N_fail(pi) * C_fail
- lambda * Complexity(pi)
```

这把流程复用变成一个优化问题。

## 11. 信息论视角

融合模型是否真的有价值，可以用信息论理解。

如果：

```text
I(A; P | S) > 0
```

说明在已知状态 `S` 后，workflow 前缀 `P` 仍然提供额外预测信息。

如果：

```text
I(A; S | P) > 0
```

说明在已知 workflow 前缀后，状态 `S` 仍然提供额外信息。

因此，融合模型真正要验证的是：

```text
I(A; S, P) > max(I(A; S), I(A; P))
```

也就是说：

> 状态信息和流程前缀信息是否具有互补性？

这是一个很适合数学系学生深入展开的问题。

## 12. 这段科研过程证明了什么

这段过程不是简单写代码，而是完整经历了科研中的关键动作：

| 阶段 | 具体表现 |
|---|---|
| 需求识别 | 从 Agent 重复规划成本问题出发 |
| 范围收敛 | 避免做完整系统，先做可数学化问题 |
| 数学建模 | 将轨迹建成状态-动作随机过程 |
| 指标设计 | 将 accuracy 和 recall 定为核心目标 |
| 工程实现 | 完成可运行 Python 项目 |
| 验证 | 运行 E2E 实验和测试 |
| 发现问题 | 发现 DAG 与状态模型职责割裂 |
| 再抽象 | 提出状态条件概率工作流图 |
| 下一轮设计 | 计划验证融合模型是否同时提升预测和复用价值 |

这说明我的科研推进方式不是“先有一个漂亮结论”，而是：

```text
先提出可检验问题；
再实现最小模型；
用实验暴露问题；
再把问题提升到更深的数学抽象。
```

## 13. 当前研究资产清单

### 13.1 原始任务与思路

- `agent-state-transition-project-draft.md`

### 13.2 第一阶段完整报告

- `PROJECT_REPORT.md`
- `docs/research_design.md`
- `docs/mathematical_mapping.md`
- `docs/requirements_spec.md`
- `docs/architecture.md`

### 13.3 DAG 增量材料

- `docs/increments/2026-06-13-dag-graph-model-design.md`
- `docs/increments/2026-06-13-dag-graph-e2e-results.md`
- `outputs/increments/dag_model_report.md`

### 13.4 实验代码

- `src/agent_flow_miner/`
- `tests/`

### 13.5 实验结果

- `outputs/tables/metrics.csv`
- `outputs/tables/per_tool_recall.csv`
- `outputs/tables/dag_edges.csv`
- `outputs/figures/`

## 14. 下一轮研究计划

下一轮不应该只是继续加模型，而应该围绕一个更明确的问题：

> 状态信息和 workflow 前缀信息是否可以统一为一个增强状态概率图，从而同时提升 next-action prediction、稳定性识别和 workflow reuse value？

建议下一步做：

1. 实现 `state_conditioned_workflow_graph`。
2. 比较：

```text
P(a | s)
P(a | p)
P(a | s, p)
```

3. 增加条件互信息估计：

```text
I(A; P | S)
I(A; S | P)
```

4. 评估路径级指标：

```text
path success rate
workflow reuse coverage
average saved steps
net saved token cost
failure under reuse
```

5. 用真实公开数据集复验：

- AppWorld；
- BFCL；
- ToolBench。

## 15. 最终方法论总结

这次项目形成的科研方法可以概括为：

```text
从真实系统痛点出发；
压缩成可数学建模的最小问题；
用 baseline 确认模型是否真的有增量价值；
用 accuracy 和 recall 防止虚假提升；
用可视化理解结构；
用失败结果发现新问题；
再把新问题提升成更统一的数学模型。
```

如果要用一句话概括：

> 本项目最重要的成果不是某一个模型，而是把一个模糊的 Agent workflow 复用想法，推进成了一个可验证、可迭代、可继续深化的数学研究问题。
## 16. 新增迭代记录：DAG 从预测模型转为 workflow-level 结构模型

这一次新增需求来自一个关键认识：

> 判断 AI Agent 方法是否有效，最重要的不是先选择模型，而是先定义问题、目标和度量。

前一轮实验已经说明，DAG 在 next-action prediction 上强于 bigram，但弱于 `state_markov`。如果只用 accuracy 和 macro recall 评价 DAG，就会低估它的独特价值。新的问题定义变成：

```text
DAG 是否能够发现可复用、可压缩、可迁移的 workflow 结构？
```

于是本轮把 DAG 的评价目标从单步预测扩展为三件事：

1. workflow 复用：能否在当前 prefix 后提出多步 macro？
2. 流程压缩：能否把重复 action sequence 压缩成更少的 workflow units？
3. 子流程发现：能否找出高支持度、高稳定性、高成功率的 reusable subworkflow？

这体现了科研过程中的一次重要转折：

```text
模型比较 -> 发现评价目标不匹配 -> 重新定义问题 -> 设计 workflow-level 指标 -> 实现 E2E 验证
```

本轮新增产物包括：

- `src/agent_flow_miner/workflow_mining.py`
- `outputs/tables/dag_subworkflows.csv`
- `outputs/tables/dag_workflow_reuse.csv`
- `outputs/tables/dag_compression_summary.csv`
- `outputs/figures/dag_reuse_compression.png`
- `outputs/figures/dag_subworkflow_discovery.png`
- `outputs/increments/dag_workflow_reuse_e2e_report.md`
- `docs/increments/2026-06-13-dag-workflow-reuse-compression-subflow-e2e.md`

本轮结果说明：DAG 的主要价值不是替代 `state_markov` 做下一步工具预测，而是作为 workflow graph miner，把重复稳定路径抽象成 reusable workflow unit。这个结论比“DAG 准确率是否最高”更贴近 AgentFlowMiner 的长期研究目标。

## 第 6 轮：统一概率图模型与级联方案比较

### 新需求

前几轮讨论后形成一个更深的问题：

```text
下一步动作预测、当前位置是否稳定、稳定后复用哪段 workflow，
是否应该由两个独立方法级联完成？
```

如果 state 模型和 DAG 模型分开做决策，再用规则合并，可能会出现目标不一致、置信度难校准、冲突样本需要额外规则等问题。因此提出新增需求：

```text
用统一概率图模型在同一空间中完成预测、稳定性判断、workflow 复用、流程压缩和子流程发现。
```

### 建模抽象

把 agent 当前决策位置写成：

```text
z_t = (s_t, p_t)
```

其中：

- `s_t` 是当前离散状态；
- `p_t` 是 bounded workflow prefix；
- `a_t` 是下一步动作。

统一模型学习：

```text
P(a_t | s_t, p_t)
```

级联方案学习两个边缘视角：

```text
P(a_t | s_t)
P(a_t | p_t)
```

再用规则合并。两者的第一性差异是：

```text
级联 = decision fusion
统一 = sufficient-statistic fusion
```

### 实现

新增代码：

- `src/agent_flow_miner/unified_model.py`
- `tests/test_unified_model.py`

修改代码：

- `src/agent_flow_miner/evaluation.py`
- `src/agent_flow_miner/workflow_mining.py`
- `src/agent_flow_miner/visualization.py`
- `src/agent_flow_miner/experiment.py`

新增模型：

```text
cascade_state_dag
state_conditioned_workflow_graph
```

重要约束：旧 baseline 顺序保持不变，`dag_workflow_graph` 仍然是第五个模型。

### 验证

命令：

```powershell
python -m pytest -q
python -m agent_flow_miner.cli run
```

结果：

```text
15 passed
best_model = state_conditioned_workflow_graph
```

### 量化发现

融合模型相对级联方案：

| 指标 | 结果 |
|---|---:|
| DeltaAccuracy | +0.019 |
| DeltaMacroRecall | +0.021 |
| DeltaNLL | +0.050 |
| DeltaBrier | +0.024 |
| ConflictGain | +0.137 |
| DeltaCorrectStepRecall | -0.031 |
| DeltaCompressionGain | +0.000 |
| DeltaUtility | -12 |

条件信息结果：

| 指标 | 结果 |
|---|---:|
| H(A\|S) | 0.024 |
| H(A\|P) | 0.220 |
| H(A\|S,P) | 0.016 |
| I(A;P\|S) | 0.008 |
| I(A;S\|P) | 0.204 |

### 研究结论

这轮实验给出一个比预期更有价值的结论：

```text
统一概率图模型在预测、校准、冲突消解、信息论必要性上成立；
但在当前合成数据上，workflow 复用和压缩收益尚未超过级联方案。
```

这说明融合方法不是“天然全胜”，它的优势首先体现在统一决策和冲突处理；workflow 复用层面的额外收益需要更真实的 benchmark、更丰富的状态变量，或者把 backoff 权重从固定规则改成可学习参数。

### 新交付件

- `docs/requirements_unified_probabilistic_workflow_graph.md`
- `docs/increments/2026-06-13-unified-probabilistic-workflow-graph-e2e.md`
- `outputs/increments/unified_probabilistic_workflow_graph_report.md`
- `outputs/tables/fusion_vs_cascade_value.csv`
- `outputs/tables/unified_information_gain.csv`
- `outputs/tables/fusion_vs_cascade_conflicts.csv`
- `outputs/figures/fusion_vs_cascade_value.png`
- `outputs/figures/unified_information_gain.png`
- `outputs/figures/fusion_cascade_reuse_comparison.png`
- `outputs/figures/unified_context_stability.png`
