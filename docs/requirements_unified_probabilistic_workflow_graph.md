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

### 4.5 融合方案相对级联方案的独特价值

本需求特别强调：统一概率工作流图模型的价值，不只是相对于单独的 `state_markov` 或单独的 `dag_workflow_graph`，而是相对于“两阶段级联方案”的价值。

两阶段级联方案可以表示为：

```text
step 1: state model 判断当前位置是否稳定 / 预测下一步
step 2: DAG model 根据 workflow 前缀寻找可复用流程
```

也就是分别使用：

```text
P(a | s)
P(a | p)
```

再用规则把两个结果拼接起来。

这种级联方案的问题是：两个模型在两个不同空间里做决策，优化目标不完全一致。状态模型可能认为当前位置稳定，但 DAG 找到的路径未必适合当前状态；DAG 可能找到高频路径，但该路径在当前错误状态、预算状态或 recovery 状态下未必应该复用。

统一模型则把决策空间定义为：

```text
z = (s,p)
```

并直接学习：

```text
P(a | z) = P(a | s,p)
```

因此它不是“先问状态模型，再问 DAG 模型”，而是直接问：

```text
在当前状态和当前 workflow 位置共同给定时，下一步以及后续流程怎么走最合理？
```

它相对级联方案的独特价值包括：

| 价值维度 | 级联方案 | 融合方案 |
|---|---|---|
| 决策空间 | 分别在 `S` 和 `P` 上决策 | 在统一空间 `Z=S×P` 上决策 |
| 交互建模 | 难以自然表达 state-prefix 交互 | 直接学习 `P(a|s,p)` |
| 误差传播 | 第一阶段错误会传给第二阶段 | 统一分布下直接决策，误差路径更短 |
| 置信度来源 | 多个模型的置信度需要再校准 | prediction、stability、reuse 来自同一分布 |
| workflow 复用 | 找到“常见路径” | 找到“当前状态下可复用路径” |
| 目标函数 | prediction、DAG mining、threshold 分开调 | 可直接优化条件期望收益 |

从问题域上看，融合方法更接近真实 agent 决策：Agent 并不是先独立判断状态、再独立找流程，而是在一个具体任务状态和流程位置下选择下一步行动。

因此，该需求的研究价值可以概括为：

```text
把 state decision 与 workflow decision 合并为统一空间决策，
从而减少级联误差和目标不一致，并更直接地优化 workflow reuse 的条件期望收益。
```

需要注意的是，统一空间不保证必然得到全局最优。它的优势是“更接近直接优化真实目标”，但代价是空间变大、样本更稀疏。因此后续实现必须配合 backoff、平滑、支持度阈值和信息增益检验。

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

### 11.11 统一空间决策与级联决策的数学差异

级联方案的数学结构可以抽象为两个分离估计：

```text
P_1(a | s)
P_2(a | p)
```

然后用一个外部规则：

```text
R(P_1, P_2, theta)
```

决定是否复用 workflow。

这意味着它的最终决策不是直接来自一个统一概率分布，而是来自多个中间判断的组合。若第一阶段判断错误，第二阶段可能在错误前提下继续选择 workflow，形成误差传播。

融合方案直接在统一空间中建模：

```text
Z = S × P
P(a | z) = P(a | s,p)
```

因此它可以把决策写成：

```text
a* = argmax_a P(a | s,p)
```

若考虑多步 workflow 复用，则可以写成：

```text
pi* =
argmax_pi E[saved_cost - failure_penalty | s_t, p_t, pi]
```

这说明统一模型可以直接优化“在当前条件下复用哪段 workflow 的期望收益最高”，而不是先预测、再找图、再调阈值。

### 11.12 更接近最优解的条件

融合方法并不自动保证全局最优，但在以下条件下，它比级联方案更接近真实最优决策：

1. `S` 和 `P` 之间存在交互项；
2. `I(A;P|S) > 0`，说明 prefix 在 state 之外有额外信息；
3. `I(A;S|P) > 0`，说明 state 在 prefix 之外有额外信息；
4. `H(A|S,P)` 明显低于 `H(A|S)` 和 `H(A|P)`；
5. 联合上下文 `(s,p)` 有足够支持度，或 backoff 机制足够稳定。

当这些条件成立时，统一模型学习的是更接近真实决策边界的对象：

```text
decision boundary in Z = S × P
```

而不是两个低维投影空间中的边界：

```text
decision boundary in S
decision boundary in P
```

### 11.13 收敛迭代时间的理解

这里的“收敛迭代时间短”不应理解为数学优化算法一定更快收敛，而应理解为研究和系统迭代路径更短。

级联方案的迭代链条通常是：

```text
调 state model
-> 调 DAG subworkflow mining
-> 调 reuse threshold
-> 调二者冲突规则
-> 再观察最终 workflow 效果
```

融合方案的迭代链条更直接：

```text
学习 P(a|s,p)
-> 评估 prediction / stability / reuse / compression
-> 调 backoff、support、theta
```

因此它可能减少：

- 中间规则数量；
- 级联误差来源；
- 多模型置信度校准成本；
- state 判断和 DAG 判断不一致导致的反复修补。

更准确的需求表述是：

```text
统一空间决策有望缩短策略迭代路径，而不是保证数值优化迭代次数一定更少。
```

### 11.14 统一空间的代价

统一空间的主要代价是状态空间变大：

```text
|Z| = |S| × |P|
```

这会带来：

- 联合上下文稀疏；
- 对训练样本数量更敏感；
- 低支持度路径容易过拟合；
- 需要更强的 smoothing 和 backoff；
- 需要报告 support，不能只报告概率。

因此，统一模型的实现必须遵守：

```text
joint model when support is high
state/prefix backoff when support is low
global prior when both are sparse
```

也就是说，统一模型的价值来自统一空间决策，但可用性依赖稳定的回退机制。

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

### 13.6 融合方法相对级联方案的独特收益指标

本需求需要专门评估：

```text
fusion model vs cascade baseline
```

而不只是评估：

```text
fusion model vs state model
fusion model vs DAG model
```

因为本需求的核心主张是：统一概率工作流图相比“两阶段级联方案”具有独特价值。

级联基线定义为：

```text
Cascade:
  state_markov 先判断当前位置 / 下一步动作
  dag_workflow_graph 再根据 workflow prefix 找可复用流程
  最后用显式规则合并二者
```

融合方案定义为：

```text
Fusion:
  直接学习 P(a | s,p)
  在统一空间 z=(s,p) 上完成预测、稳定性判断和 workflow 复用
```

#### 13.6.1 预测增量收益

比较融合方法相对级联方案在单步预测上的收益：

```text
DeltaAccuracy = Accuracy_fusion - Accuracy_cascade
DeltaMacroRecall = MacroRecall_fusion - MacroRecall_cascade
DeltaNLL = NLL_cascade - NLL_fusion
DeltaBrier = Brier_cascade - Brier_fusion
```

其中 `DeltaNLL > 0` 和 `DeltaBrier > 0` 表示融合模型给出的概率分布质量更好。

#### 13.6.2 联合信息收益

融合方法是否有数学必要性，主要看：

```text
I(A;P|S) = H(A|S) - H(A|S,P)
I(A;S|P) = H(A|P) - H(A|S,P)
```

判断标准：

```text
I(A;P|S) > 0
I(A;S|P) > 0
H(A|S,P) < H(A|S)
H(A|S,P) < H(A|P)
```

若成立，说明 state 和 workflow prefix 都提供独立信息，统一空间不是简单工程拼接。

#### 13.6.3 级联冲突样本收益

级联方案的关键弱点是 state 判断和 DAG 判断可能冲突。定义冲突样本：

```text
state_prediction != dag_prediction
```

或：

```text
state_reuse_decision != dag_reuse_decision
```

在这些样本上比较：

```text
ConflictGain =
Accuracy_fusion_on_conflicts
-
Accuracy_cascade_on_conflicts
```

如果 `ConflictGain > 0`，说明融合方法确实更擅长处理 state 与 workflow prefix 不一致的场景。

#### 13.6.4 workflow 复用收益

比较融合方法与级联方案的复用质量：

```text
DeltaReusePrecision =
ReusePrecision_fusion - ReusePrecision_cascade

DeltaCorrectStepRecall =
CorrectStepRecall_fusion - CorrectStepRecall_cascade

DeltaFalseReuseRate =
FalseReuseRate_cascade - FalseReuseRate_fusion
```

更公平的比较方式是固定约束：

```text
reuse_precision >= 0.8
```

然后比较：

```text
CorrectStepRecall_fusion
CorrectStepRecall_cascade
```

如果融合方法在同等 precision 约束下有更高 recall，说明它能更安全地复用更多 workflow。

#### 13.6.5 净系统收益

定义统一效用函数：

```text
U =
saved_steps * C_step
+ saved_tokens * C_token
- wrong_reuse * C_fail
```

比较：

```text
DeltaUtility = U_fusion - U_cascade
```

若：

```text
DeltaUtility > 0
```

说明融合方法带来了真实系统收益，而不只是指标改善。

#### 13.6.6 流程压缩收益

比较：

```text
DeltaCompressionGain =
CompressionGain_fusion - CompressionGain_cascade

DeltaCoveredStepRate =
CoveredStepRate_fusion - CoveredStepRate_cascade
```

若融合方法在相同错误率或相同 reuse precision 下压缩更多步骤，说明它发现的是“当前状态下可复用的流程”，而不仅是“历史高频流程”。

#### 13.6.7 迭代成本收益

融合方法相对级联方案的另一个价值是减少系统调参和规则拼接成本。可定义：

```text
TuningCost =
number_of_hyperparameters
+ number_of_validation_runs
+ number_of_manual_rules
```

比较：

```text
DeltaTuningCost =
TuningCost_cascade - TuningCost_fusion
```

这里的“收敛更快”不指优化算法一定更快，而是指达到目标系统指标所需的研究和调参迭代路径更短。

### 13.7 fusion vs cascade 最终评价表

| 独特价值 | 推荐指标 | 判断标准 |
|---|---|---|
| 预测收益 | `DeltaAccuracy`, `DeltaMacroRecall`, `DeltaNLL` | fusion 优于 cascade |
| 信息收益 | `I(A;P|S)`, `I(A;S|P)` | 二者大于 0 |
| 冲突处理收益 | `ConflictGain` | fusion 在冲突样本上更准 |
| 复用收益 | `DeltaReusePrecision`, `DeltaCorrectStepRecall` | 同等 precision 下 recall 更高 |
| 压缩收益 | `DeltaCompressionGain`, `DeltaCoveredStepRate` | 覆盖更多步骤且不增加错误 |
| 系统收益 | `DeltaUtility` | 净收益为正 |
| 迭代收益 | `DeltaTuningCost` | 更少规则或验证轮次达到目标 |

因此，融合方案相对级联方案的独特价值应被定量定义为：

```text
joint information gain
+ conflict resolution gain
+ net workflow reuse utility
+ compression gain
+ reduced tuning cost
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
| AC-11 | fusion vs cascade 对照 | 后续实现必须显式构造 cascade baseline，并报告 fusion 相对 cascade 的增量收益 |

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

## 19. E2E 实现与量化验收结果

本需求已经完成一次端到端增量实现。实现保持旧 baseline 顺序不变：

```text
majority
bigram_previous_tool
state_markov
second_order_state
dag_workflow_graph
```

并在其后追加：

```text
cascade_state_dag
state_conditioned_workflow_graph
```

### 19.1 新增代码交付件

| 文件 | 内容 |
|---|---|
| `src/agent_flow_miner/unified_model.py` | 统一概率图模型与级联对照模型 |
| `src/agent_flow_miner/evaluation.py` | 条件熵、条件互信息、冲突收益、fusion-vs-cascade 增量指标 |
| `src/agent_flow_miner/workflow_mining.py` | 通用模型稳定窗口复用、概率子流程发现 |
| `src/agent_flow_miner/visualization.py` | fusion-vs-cascade 收益、信息增益、复用压缩、稳定上下文图 |
| `src/agent_flow_miner/experiment.py` | E2E 训练、评估、表格、图、报告生成 |
| `tests/test_unified_model.py` | 联合上下文、信息增益、通用复用评估测试 |

### 19.2 本次 E2E 量化结论

默认合成轨迹运行规模：

```text
events = 1713
train examples = 1199
test examples = 514
```

融合模型相对级联模型的预测收益：

| 指标 | 结果 |
|---|---:|
| DeltaAccuracy | +0.019 |
| DeltaMacroRecall | +0.021 |
| DeltaTopKAccuracy | +0.002 |
| DeltaNLL | +0.050 |
| DeltaBrier | +0.024 |
| ConflictGain | +0.137 |

解释：`DeltaNLL` 与 `DeltaBrier` 定义为 cascade loss minus fusion loss，因此为正表示融合模型概率质量更好。`ConflictGain=+0.137` 表示在 state 与 DAG 预测不一致的 73 个样本上，统一模型比级联规则更能处理冲突。

信息增益结果：

| 指标 | 结果 |
|---|---:|
| H(A\|S) | 0.024 |
| H(A\|P) | 0.220 |
| H(A\|S,P) | 0.016 |
| I(A;P\|S) | 0.008 |
| I(A;S\|P) | 0.204 |

解释：`H(A|S,P)` 低于 `H(A|S)` 与 `H(A|P)`，说明联合空间确实降低了动作不确定性。`I(A;S|P)` 明显为正，说明仅靠 workflow prefix 不够，state 对下一步动作仍有独立贡献。

workflow 稳定窗口复用结果：

| 方法 | Reuse Precision | Correct Step Recall | Compression Gain | Net Saved Steps |
|---|---:|---:|---:|---:|
| Cascade | 1.000 | 0.860 | 0.605 | 311 |
| Unified | 1.000 | 0.829 | 0.582 | 299 |

字典式子流程压缩结果：

| 方法 | Compression Gain | Covered Step Rate |
|---|---:|---:|
| Cascade | 0.646 | 0.909 |
| Unified | 0.646 | 0.909 |

### 19.3 对“融合相对级联独特价值”的结论

本次实验支持的结论：

1. 统一概率图模型在 next-action prediction 上优于级联方案，accuracy、macro recall、NLL、Brier 均改善。
2. 统一模型在 state 与 DAG 冲突样本上明显更强，说明“统一空间决策”确实减少了后处理规则的冲突损失。
3. 条件互信息表明 state 与 workflow prefix 并非完全冗余，联合建模有数学必要性。

本次实验尚未支持的结论：

1. 在当前合成数据和当前固定 backoff 权重下，统一模型的 workflow 稳定窗口复用收益没有超过级联方案。
2. 字典式压缩收益与级联持平，说明当前子流程发现主要由轨迹重复结构决定，state-conditioned 约束还没有带来额外压缩增益。

因此，本需求的科学结论应表述为：

```text
统一概率图模型已经验证出预测、校准、冲突消解和信息论层面的独特价值；
但在 workflow 复用与流程压缩层面，仍需要真实 benchmark、更丰富状态变量或可学习 backoff 权重来验证额外收益。
```

### 19.4 新增输出

| 输出 | 内容 |
|---|---|
| `outputs/tables/fusion_vs_cascade_value.csv` | 融合模型相对级联模型的增量收益 |
| `outputs/tables/unified_information_gain.csv` | 条件熵与条件互信息 |
| `outputs/tables/fusion_vs_cascade_conflicts.csv` | 冲突样本收益 |
| `outputs/tables/unified_context_stability.csv` | 联合上下文稳定性 |
| `outputs/tables/cascade_workflow_reuse.csv` | 级联稳定窗口复用曲线 |
| `outputs/tables/fusion_workflow_reuse.csv` | 融合稳定窗口复用曲线 |
| `outputs/figures/fusion_vs_cascade_value.png` | 增量收益条形图 |
| `outputs/figures/unified_information_gain.png` | 信息增益图 |
| `outputs/figures/fusion_cascade_reuse_comparison.png` | 复用/压缩曲线对比 |
| `outputs/figures/unified_context_stability.png` | 稳定上下文散点图 |
| `outputs/increments/unified_probabilistic_workflow_graph_report.md` | E2E 增量实验报告 |

### 19.5 验证命令

```powershell
python -m pytest -q
python -m agent_flow_miner.cli run
```

本次验证结果：

```text
15 passed
best_model = state_conditioned_workflow_graph
```
