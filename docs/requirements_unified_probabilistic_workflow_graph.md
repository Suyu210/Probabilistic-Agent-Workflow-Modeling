# 需求分析：统一概率工作流图模型

日期：2026-06-13  
项目：AgentFlowMiner  
文档类型：新增需求分析文档  
需求状态：已分析，待后续设计与实现  
兼容性要求：新增能力必须保持已有 baseline、DAG 方法、E2E 输出和测试不被破坏。

## 1. 需求背景

AgentFlowMiner 当前已经实现两类互补能力。

第一类是状态转移预测：

```text
P(a_t | s_t)
```

它回答：

```text
在当前抽象状态下，下一步最可能调用什么工具？
```

第二类是 DAG workflow 图模型：

```text
P(a_t | p_t)
```

它回答：

```text
在已经走过某段 workflow 前缀后，流程通常如何继续？
```

已有实验发现：

1. `state_markov` 在单步 next-action prediction 上表现最好。
2. `dag_workflow_graph` 在 workflow 复用、流程压缩和子流程发现上更有独特价值。
3. “预测下一步工具”“判断当前位置是否稳定”“稳定后复用哪段流程”高度相关，不应长期作为割裂任务处理。

因此，需要新增一个统一模型需求，把状态信息和 workflow 前缀信息放入同一个概率图框架。

## 2. 需求目标

### 2.1 总目标

建立统一概率工作流图模型：

```text
P(a_t | s_t, p_t)
```

用同一个模型同时支持：

- 下一步工具预测；
- 当前决策位置稳定性判断；
- workflow 复用；
- 流程压缩；
- 子流程发现；
- 状态信息与 workflow 前缀信息的贡献分析。

### 2.2 研究目标

该需求不仅是工程功能扩展，也服务于一个核心研究问题：

> 状态条件信息 `s_t` 与 workflow 前缀信息 `p_t` 是否都对 agent 下一步动作具有独立贡献？如果有，将二者融合是否能得到更稳定、更可复用、更可压缩的 workflow 表示？

## 3. 当前问题与缺口

| 当前能力 | 已解决问题 | 仍然存在的缺口 |
|---|---|---|
| `state_markov` | 能较好预测下一步工具 | 不直接表达多步 workflow 结构 |
| `dag_workflow_graph` | 能发现重复流程和子流程 | 不知道当前状态是否允许继续复用该路径 |
| confidence-gated reuse | 能按置信度控制复用风险 | 置信度来自单一模型，不能同时考虑状态和路径 |
| DAG compression | 能压缩重复动作序列 | 缺少状态条件下的复用判断 |

新的统一模型要解决的核心缺口是：

```text
把“局部状态决策”和“多步 workflow 结构”统一到一个概率图模型里。
```

## 4. 问题域直观分析

### 4.1 为什么单独的状态模型不够

状态模型关注：

```text
当前处在什么任务情境？
```

它可以利用 `task_type`、`current_phase`、`previous_tool_type`、`error_flag`、`evidence_flag`、`budget_bucket` 等信息，判断当前局部条件下下一步最可能是什么。

但它的不足是：它不直接表达“这条任务已经走到了哪段流程”。例如两个状态都处于 `verification`，但一个 trace 可能来自：

```text
planner -> search -> browse -> extract -> verify
```

另一个 trace 可能来自：

```text
planner -> inspect_code -> edit_code -> run_tests
```

它们的 workflow 语义不同，后续复用路径也不同。单纯的 `P(a_t | s_t)` 容易丢失这种多步流程位置信息。

### 4.2 为什么单独的 DAG 前缀模型也不够

DAG 前缀模型关注：

```text
已经走过的流程通常如何继续？
```

它可以发现：

```text
clean_data -> fit_model -> evaluate_model -> plot_results
```

这类高频、可复用、可压缩的流程片段。

但它的不足是：它不知道当前状态是否允许继续沿着历史常见路径走。

例如：

```text
inspect_code -> edit_code -> run_tests
```

如果测试通过，下一步可能是：

```text
final
```

但如果状态显示上一工具失败：

```text
previous_status = error
current_phase = recovery
```

那么下一步更可能是：

```text
inspect_code
```

因此，DAG 只知道“通常怎么走”，但不知道“现在能不能这样走”。

### 4.3 统一模型的直观含义

统一模型要回答的问题是：

```text
在当前状态下，当前这条 workflow 应该如何继续？
```

所以它同时使用：

```text
s_t = 当前局部任务状态
p_t = 当前 workflow 位置
```

并学习：

```text
P(a_t | s_t, p_t)
```

直观上：

- `s_t` 决定“当前条件是否允许继续”；
- `p_t` 决定“当前流程通常如何继续”；
- `(s_t,p_t)` 共同决定“当前最合理的下一步”。

这就是从问题域到统一模型的核心映射。

### 4.4 三类任务在统一模型中的关系

统一模型把三个看似不同的任务变成同一个概率分布的不同使用方式。

| 任务 | 统一模型中的表达 |
|---|---|
| 下一步动作预测 | `argmax_a P(a | s,p)` |
| 稳定性判断 | `H(A|s,p)` 或 `max_a P(a|s,p)` |
| workflow 复用 | 沿路径连续检查 `P(a_{t+r}|s_{t+r},p_{t+r}) >= theta` |

因此，该需求不是简单新增一个模型，而是把 AgentFlowMiner 的研究对象从“单步动作预测”提升为“状态条件下的 workflow 概率结构”。

## 5. 范围

### 5.1 本需求范围内

| 项 | 内容 |
|---|---|
| 模型需求 | 新增 `state_conditioned_workflow_graph` 或同等命名的统一模型 |
| 数学对象 | 学习 `P(a_t | s_t, p_t)` |
| 预测能力 | 输出 next-action 概率分布 |
| 稳定性能力 | 输出 confidence、entropy、low-entropy 状态前缀 |
| workflow 能力 | 支持复用、压缩、子流程发现 |
| 信息分析 | 输出 `I(A;P|S)` 和 `I(A;S|P)` |
| 文档要求 | 新增设计文档、实验报告、指标解释 |
| 测试要求 | 保留旧测试，新增联合模型测试 |

### 5.2 本需求范围外

| 项 | 说明 |
|---|---|
| 生产级 agent orchestrator | 本项目仍是离线研究原型 |
| 大规模神经网络训练 | 当前阶段保持 count-based / probabilistic graph 方法 |
| 替换旧 baseline | 新模型只能追加，不能覆盖已有模型 |
| 在线真实工具执行 | 只分析历史轨迹与离线预测 |
| 外部 benchmark adapter | 可作为后续需求，不在本需求中强制实现 |

## 6. 干系人与使用场景

| 角色 | 关心点 |
|---|---|
| 研究者 | 方法是否有数学定义、是否有创新性、是否可验证 |
| 数学系学生 | 问题域如何映射为概率图、熵、互信息和压缩问题 |
| 工程实现者 | 是否能在现有代码结构中增量实现 |
| 评审者 | 是否保留 baseline、公平比较、指标充分 |
| 后续论文读者 | 模型和实验结论是否可解释 |

### 6.1 使用场景 UC-1：下一步动作预测

输入当前状态和动作历史：

```text
s_t = current abstract state
p_t = bounded action prefix
```

模型输出：

```text
P(a_t | s_t, p_t)
```

系统选择：

```text
argmax_a P(a | s_t, p_t)
```

### 6.2 使用场景 UC-2：判断当前位置是否稳定

模型计算：

```text
H(A | s_t, p_t)
```

或：

```text
max_a P(a | s_t, p_t)
```

如果熵低或最大概率高，则该位置被认为稳定。

### 6.3 使用场景 UC-3：复用一段 workflow

模型从当前 `(s_t,p_t)` 向前展开多步动作。若每一步都满足：

```text
P(a_{t+r} | s_{t+r}, p_{t+r}) >= theta
```

则生成一个 macro workflow candidate。

### 6.4 使用场景 UC-4：发现可复用子流程

在训练轨迹中寻找高支持度、高稳定性、高成功率路径：

```text
pi = (a_i, ..., a_j)
```

输出可复用 subworkflow 列表。

### 6.5 使用场景 UC-5：解释 state 与 prefix 的贡献

计算：

```text
I(A;P|S)
I(A;S|P)
```

判断前缀信息和状态信息是否都不可替代。

## 7. 术语定义

| 术语 | 定义 |
|---|---|
| `s_t` | 当前抽象状态 |
| `p_t` | 当前动作历史前缀或有界后缀 |
| `a_t` | 下一步动作或工具调用 |
| `z_t` | 增强状态，`z_t=(s_t,p_t)` |
| confidence | 最大动作概率 |
| entropy | 动作分布不确定性 |
| workflow reuse | 自动复用一段多步工具调用流程 |
| process compression | 用 macro unit 替代重复动作序列 |
| subworkflow discovery | 挖掘可复用流程片段 |
| backoff | 联合上下文稀疏时退回简单模型 |

## 8. 数据需求

### 8.1 输入数据

继续使用现有事件 schema：

```text
trace_id, step_index, task_type, phase, tool_name, tool_type
```

可选字段：

```text
status, evidence_obtained, budget_remaining, cost_tokens, latency_ms, metadata
```

### 8.2 派生数据

统一模型需要从事件中派生：

| 字段 | 来源 |
|---|---|
| `state_key` | `state_abstraction.py` |
| `prefix_key` | 每条 trace 的历史 action suffix |
| `joint_key` | `(state_key, prefix_key)` |
| `action` | 当前 `tool_type` |
| `success` | `status` |
| `cost` | `cost_tokens` |

### 8.3 数据切分要求

必须继续按 trace 切分训练集和测试集，避免同一条 trace 的不同步骤同时出现在训练与测试中造成泄漏。

## 9. 功能需求

| ID | 功能需求 | 验收标准 |
|---|---|---|
| UFR-1 | 保留已有模型 | `majority`、`bigram_previous_tool`、`state_markov`、`second_order_state`、`dag_workflow_graph` 仍输出 |
| UFR-2 | 新增统一模型 | `metrics.csv` 新增统一模型行 |
| UFR-3 | 联合上下文计数 | 能统计 `N(s,p,a)` |
| UFR-4 | 联合概率预测 | 能输出 `P(a|s,p)` |
| UFR-5 | 稀疏回退 | 联合上下文缺失时能回退到 `P(a|s)`、`P(a|p)` 或 `P(a)` |
| UFR-6 | 稳定性输出 | 输出 confidence 与 entropy |
| UFR-7 | workflow 复用评估 | 输出 reuse precision、correct step recall、false reuse rate |
| UFR-8 | 流程压缩评估 | 输出 compression ratio、compression gain、covered step rate |
| UFR-9 | 子流程发现 | 输出 state-conditioned subworkflow candidates |
| UFR-10 | 信息贡献分析 | 输出 `I(A;P|S)`、`I(A;S|P)` 或其经验估计 |
| UFR-11 | 可视化 | 输出统一模型相关稳定性/复用/压缩图 |
| UFR-12 | 增量报告 | 输出独立 E2E report |

## 10. 非功能需求

| ID | 非功能需求 | 说明 |
|---|---|---|
| UNFR-1 | 向后兼容 | 新增功能不得破坏旧 baseline 和旧输出 |
| UNFR-2 | 可解释 | 优先使用 count-based probabilistic graph |
| UNFR-3 | 轻量运行 | 适合普通 laptop 跑通 |
| UNFR-4 | 可复现 | 默认 synthetic 数据和随机种子保持稳定 |
| UNFR-5 | 可测试 | 新增模型、backoff、信息指标必须有测试 |
| UNFR-6 | 可比较 | 与 state model 和 DAG model 使用同一测试集 |
| UNFR-7 | 文档完整 | 需求、设计、指标、结果均有增量文档 |

## 11. 数学需求

### 11.1 核心数学对象

定义：

```text
z_t = (s_t, p_t)
```

学习：

```text
P(a_t | z_t) = P(a_t | s_t, p_t)
```

### 11.2 概率估计

基本估计：

```text
P(a | s,p)
=
(N(s,p,a)+alpha)
/
(sum_a N(s,p,a)+alpha|A|)
```

### 11.3 回退估计

推荐实现：

```text
P(a | s,p)
=
lambda_1 P_joint(a|s,p)
+ lambda_2 P_state(a|s)
+ lambda_3 P_prefix(a|p)
+ lambda_4 P_global(a)
```

约束：

```text
lambda_i >= 0
sum_i lambda_i = 1
```

### 11.4 图模型分解

轨迹联合分布可写为：

```text
P(tau)
=
P(z_0)
prod_t
P(a_t | s_t,p_t)
P(s_{t+1}|s_t,a_t)
P(p_{t+1}|p_t,a_t)
```

其中：

```text
p_{t+1} = suffix_k(p_t concat a_t)
```

### 11.5 信息论检验

需要估计：

```text
I(A;P|S) = H(A|S) - H(A|S,P)
I(A;S|P) = H(A|P) - H(A|S,P)
```

如果二者都明显大于 0，说明状态信息和 workflow 前缀信息都具有独立价值。

### 11.6 乘积空间理解

统一模型的数学本质是：在状态空间和 workflow 前缀空间的乘积空间上学习动作分布。

设：

```text
S = 状态空间
P = workflow 前缀空间
A = 动作空间
```

则增强状态空间为：

```text
Z = S × P
```

模型学习的是：

```text
P(A | Z) = P(A | S, P)
```

这说明统一模型不是把两个模型机械相加，而是把 agent 决策位置重新定义为：

```text
当前位置 = 当前任务状态 × 当前流程位置
```

### 11.7 与旧模型的退化关系

统一模型包含已有两个模型作为特例。

如果忽略 workflow 前缀：

```text
P(a | s,p) -> P(a | s)
```

则退化为 `state_markov`。

如果忽略当前状态：

```text
P(a | s,p) -> P(a | p)
```

则退化为 `dag_workflow_graph`。

因此它满足向后兼容的数学解释：旧模型不是被否定，而是统一模型在不同信息投影下的边缘版本。

### 11.8 作为马尔可夫化的历史摘要

原始 agent 行为可能依赖完整历史：

```text
P(a_t | a_0, ..., a_{t-1}, s_0, ..., s_t)
```

但完整历史维度太高，无法稳定估计。统一模型用：

```text
z_t = (s_t,p_t)
```

作为历史摘要，近似：

```text
P(a_t | a_{<t}, s_{\le t}) ≈ P(a_t | s_t,p_t)
```

这可以理解为一种有结构的马尔可夫化：不是只假设当前状态足够，也不是只假设前缀足够，而是假设“当前状态 + 有界流程前缀”足够描述下一步决策。

### 11.9 熵、稳定性与复用

在统一模型中，稳定性不是额外概念，而是动作条件分布的集中程度。

定义：

```text
H(A|s,p) = - sum_a P(a|s,p) log P(a|s,p)
```

如果：

```text
H(A|s,p) low
```

说明当前位置后续动作选择高度集中，可以认为稳定。

如果：

```text
max_a P(a|s,p) high
```

说明模型对下一步动作有高置信度。

workflow 复用就是把这种低熵、高置信的局部稳定性沿路径连续连接起来。

### 11.10 压缩视角

如果某条路径：

```text
pi = (a_i, ..., a_j)
```

在多个 trace 中反复出现，并且每一步在对应 `(s,p)` 下都稳定，那么它可以被压缩为一个 macro unit：

```text
M_pi
```

压缩收益来自：

```text
saved_steps_per_use = |pi| - 1
```

从 MDL 角度，可以把目标理解为：

```text
min_G L(G) + L(D | G)
```

其中 `G` 是统一概率工作流图，`D` 是轨迹数据。若一个图能用较少结构解释大量轨迹，说明它发现了真实 workflow 规律。

## 12. 输出需求

### 12.1 表格输出

建议新增：

| 文件 | 内容 |
|---|---|
| `unified_metrics.csv` | 统一模型预测指标 |
| `unified_stability.csv` | `(s,p)` 级别 confidence、entropy、support |
| `unified_information_gain.csv` | 条件熵和条件互信息 |
| `unified_reuse_curve.csv` | 阈值下复用效果 |
| `unified_subworkflows.csv` | 状态条件下的子流程候选 |
| `unified_compression_summary.csv` | 流程压缩摘要 |

### 12.2 图表输出

建议新增：

| 图 | 含义 |
|---|---|
| unified entropy heatmap | 展示哪些状态-前缀位置稳定 |
| unified reuse-compression curve | 展示 precision、recall、compression trade-off |
| information gain bar chart | 展示 state 与 prefix 的独立贡献 |
| state-conditioned workflow graph | 展示高价值路径 |

### 12.3 文档输出

后续实现时需要新增：

```text
docs/increments/YYYY-MM-DD-unified-probabilistic-workflow-graph-design.md
outputs/increments/unified_probabilistic_workflow_graph_report.md
```

## 13. 评价指标

### 13.1 预测指标

```text
accuracy
macro_recall
per_tool_recall
top_k_accuracy
negative_log_likelihood
brier_score
```

### 13.2 稳定性指标

```text
mean_confidence
mean_entropy
low_entropy_context_rate
calibration_bins
```

### 13.3 workflow 复用指标

```text
reuse_precision
correct_step_recall
false_reuse_rate
net_saved_steps
net_token_savings
```

### 13.4 压缩指标

```text
compression_ratio
compression_gain
macro_uses
covered_step_rate
mean_macro_length
```

### 13.5 信息增益指标

```text
H(A|S)
H(A|P)
H(A|S,P)
I(A;P|S)
I(A;S|P)
```

## 14. 验收标准

| ID | 验收项 | 标准 |
|---|---|---|
| AC-1 | 旧功能保留 | 旧模型仍输出，旧测试仍通过 |
| AC-2 | 新模型输出 | `metrics.csv` 或新增表中出现统一模型结果 |
| AC-3 | 预测比较 | 与 `state_markov`、`dag_workflow_graph` 同表比较 |
| AC-4 | 稳定性结果 | 输出 entropy/confidence 表 |
| AC-5 | 信息贡献结果 | 输出条件互信息或条件熵差 |
| AC-6 | 复用曲线 | 输出 threshold trade-off |
| AC-7 | 压缩结果 | 输出 compression gain 与 covered step rate |
| AC-8 | 测试 | `python -m pytest -q` 通过 |
| AC-9 | E2E | `python -m agent_flow_miner.cli run` 成功 |
| AC-10 | 文档 | 设计文档和结果报告完整 |

## 15. 约束

1. 不修改已有 baseline 的语义。
2. 不删除已有输出表和图。
3. 不引入重型依赖。
4. 不使用测试集进行模型选择后再报告同一测试集结果。
5. 不把 synthetic 结果包装成真实 benchmark 结论。
6. 不只报告 accuracy，必须同时报告 recall 和 workflow-level 指标。

## 16. 风险与缓解

| 风险 | 原因 | 缓解 |
|---|---|---|
| 联合上下文稀疏 | `(s,p)` 组合数量较大 | smoothing、backoff、support threshold |
| 过拟合 workflow | 小样本路径被误判为稳定 | trace-level split、held-out evaluation |
| 阈值选择任意 | `theta` 影响 precision/recall | 输出完整曲线，按目标函数选择 |
| 概率未校准 | 频率估计不等于真实成功概率 | NLL、Brier、calibration bins |
| 解释复杂度上升 | 融合模型比单模型复杂 | 分别报告 state、prefix、joint 贡献 |
| 破坏旧功能 | 新模型侵入旧管线 | 新模块追加，回归测试保护 |

## 17. 后续实施建议

建议分三步实施：

### Phase 1：只做统一预测模型

新增：

```text
StateConditionedWorkflowGraphModel
```

输出：

```text
P(a|s,p)
metrics.csv
```

### Phase 2：增加稳定性与信息增益

新增：

```text
entropy table
conditional information gain table
```

验证：

```text
H(A|S,P) 是否低于 H(A|S) 和 H(A|P)
```

### Phase 3：统一 workflow 复用与压缩

新增：

```text
state-conditioned workflow reuse
state-conditioned subworkflow discovery
state-conditioned compression analysis
```

并与当前 DAG workflow-mining 结果比较。

## 18. 需求结论

本需求的核心不是“再加一个模型”，而是把 AgentFlowMiner 的研究对象提升为：

```text
state-conditioned probabilistic workflow graph
```

它用统一的条件概率：

```text
P(a_t | s_t, p_t)
```

同时连接：

- 单步预测；
- 稳定性判断；
- workflow 复用；
- 流程压缩；
- 子流程发现；
- 信息贡献分析。

从需求角度看，它是 AgentFlowMiner 下一阶段最自然的主线需求；从数学角度看，它是在 `state space × workflow-prefix space` 的乘积空间上学习 agent 行为分布。
