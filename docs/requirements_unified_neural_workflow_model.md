# 需求分析：统一神经 Workflow 模型验证计划

日期：2026-06-13  
项目：AgentFlowMiner  
文档类型：增量需求分析文档  
需求状态：计划阶段，待实现与验证  
兼容性要求：不得破坏已有 `majority`、`bigram_previous_tool`、`state_markov`、`dag_workflow_graph`、`cascade_state_dag`、`state_conditioned_workflow_graph` 及其现有输出。

## 1. 背景

AgentFlowMiner 当前已经形成三层能力：

```text
state model: P(a_t | s_t)
DAG workflow model: P(a_t | p_t)
unified probabilistic graph: P(a_t | s_t, p_t)
```

其中 `s_t` 表示当前 agent 抽象状态，`p_t` 表示当前 workflow 前缀或动作历史后缀，`a_t` 表示下一步工具或动作。

当前统一概率图模型已经证明：把 state 和 workflow prefix 放进同一个概率空间，可以提升 next-action accuracy、macro recall、NLL、Brier，并在 state 与 DAG 预测冲突时得到更好的冲突处理能力。

下一阶段需要探索一个更进一步的问题：

```text
是否可以用一个小型 AI 序列模型学习统一 workflow 表示，
同时完成下一步动作预测、稳定性判断、可复用片段发现和压缩收益估计？
```

这不是用一个大型黑盒 LLM 取代当前系统，而是在当前可解释概率图方法之上，增加一个轻量级、可验证、可回归的小型神经模型。

## 2. 宏观需求

新增一个计划性需求：

> 构建 Unified Neural Workflow Model，用一个共享表示空间学习 agent trace 的动态状态，使模型能够同时预测下一步工具、判断当前位置是否稳定、发现可复用 workflow 片段，并估计复用和压缩收益。

直观结构为：

```text
trace prefix
  -> shared encoder z_t
  -> next-action prediction
  -> stability score
  -> segment-boundary score
  -> reuse/compression value
```

数学表示为：

```text
z_t = f_theta(e_1, e_2, ..., e_t)

P(a_{t+1} | z_t)        next-action prediction
P(stable_t | z_t)       stability detection
P(boundary_t | z_t)     reusable segment boundary
V(reuse_t | z_t)        expected reuse/compression value
```

其中 `e_t` 是标准化后的 agent event，`z_t` 是统一神经表示。

## 3. 第一性原理

“下一步调用什么工具”“当前位置是否稳定”“稳定后能复用哪段流程”不是三个完全独立的问题。它们共享同一个隐含判断：

```text
agent 当前处于什么任务状态？
agent 当前处于什么流程位置？
历史轨迹是否已经进入可重复结构？
```

当前概率图模型用显式离散变量表达这个问题：

```text
z_t = (s_t, p_t)
```

下一阶段神经模型用可学习表示表达这个问题：

```text
z_t = f_theta(trace prefix)
```

因此，小模型的价值不是“模型更复杂”，而是把多个相关任务放入同一个表示学习问题中，让表示同时服务于预测、稳定性和复用。

## 4. 范围

### 4.1 范围内

| 项目 | 内容 |
|---|---|
| 新模型 | 轻量级 GRU 或 Transformer encoder |
| 规模 | 首版目标 `0.5M - 5M` 参数 |
| 输入 | AgentFlowMiner `Event` / `Example` 序列 |
| 输出 | action probabilities、stability score、boundary score、reuse value |
| 数据 | 当前 synthetic trace 做 smoke test；AppWorld 等公开 benchmark 做后续真实验证 |
| 对照 | 当前全部 baseline、DAG、cascade、unified probabilistic graph |
| 指标 | accuracy、macro recall、NLL、Brier、stability F1、subworkflow F1、compression gain、reuse precision |
| 交付 | 模型代码、训练脚本、评估脚本、表格、图、报告、测试 |

### 4.2 范围外

| 项目 | 原因 |
|---|---|
| 直接微调大型 LLM | 数据量、成本和解释性不适合作为下一步最小验证 |
| 替换已有概率图模型 | 现有模型是必要 baseline 和解释性对照 |
| 生产级在线 agent 调度 | 当前目标是研究验证，不是部署系统 |
| 只追求 accuracy | 项目核心目标同时包括 macro recall 和 workflow-level utility |

## 5. 数据需求

### 5.1 当前数据

当前 `data/raw/sample_agent_traces.jsonl` 是手写模板生成的合成 trace。它适合：

- E2E smoke test；
- 回归测试；
- 模型接口验证；
- 可视化和报告闭环；
- 确认新增功能不破坏旧功能。

但它不能证明神经模型在真实 benchmark 上有效。

### 5.2 下一阶段公开 benchmark

优先接入 AppWorld。AppWorld 是公开、可执行、可评测的高保真模拟 app 环境，不是实际用户采集日志。它适合作为下一阶段验证数据源，因为它提供任务、API、数据库状态和自动评测。

集成方式不是直接读取现成表格，而是：

```text
run AppWorld task
  -> record API/tool calls
  -> convert to AgentFlowMiner Event schema
  -> train/evaluate current and neural models
```

后续可扩展：

- BFCL：function calling / tool calling；
- ToolBench：大规模 API tool-use；
- WebLINX：网页交互 trace；
- WorkArena：企业流程任务。

### 5.3 切分原则

训练、验证、测试必须按 `trace_id` 或 `task_id` 切分，不能随机按 event 切分。

```text
train traces -> model fitting
dev traces   -> threshold and hyperparameter selection
test traces  -> final reported benchmark
```

这样可以避免同一条任务轨迹泄漏到训练和测试两边。

## 6. 模型规模估计

| 阶段 | 推荐模型 | 参数量 | 数据规模 | 目标 |
|---|---:|---:|---:|---|
| P0 | 当前概率图 / DAG | 非神经 | 当前 1713 events | 已完成，可解释 baseline |
| P1 | GRU / 小 Transformer | `0.1M - 1M` | `1万 - 5万` steps | 验证统一表示是否有效 |
| P2 | 轻量 Transformer | `1M - 5M` | `5万 - 20万` steps | 多任务学习稳定性与复用 |
| P3 | 预训练 LLM + LoRA | base `1B - 7B`，训练参数 `5M - 50M` | `10万+` 高质量 trace | 复杂自然语言和 API 文档理解 |

本增量需求建议先做 P1/P2，不建议直接进入 P3。

## 7. 功能需求

| ID | 需求 | 验收方式 |
|---|---|---|
| UNWM-FR-1 | 新增神经模型为可选模型，不影响默认 pipeline。 | 不传 neural 参数时现有 CLI 输出完全可用。 |
| UNWM-FR-2 | 将 `Example` 序列编码为 token/id 张量。 | 生成 deterministic vocabulary 和 dataset split。 |
| UNWM-FR-3 | 实现共享 encoder。 | 输入 trace prefix，输出 `z_t`。 |
| UNWM-FR-4 | 实现 next-action head。 | 输出 `P(a_{t+1}|z_t)`，可计算 accuracy、macro recall、NLL、Brier。 |
| UNWM-FR-5 | 实现 stability head。 | 输出稳定性分数，可与低熵窗口或人工标签对齐。 |
| UNWM-FR-6 | 实现 boundary/reuse head。 | 输出可复用片段边界或 macro 候选分数。 |
| UNWM-FR-7 | 支持与当前模型公平比较。 | `metrics.csv` 增加 neural 行，现有行不删除。 |
| UNWM-FR-8 | 支持 workflow-level 指标。 | 输出 reuse precision、correct step recall、compression gain。 |
| UNWM-FR-9 | 支持 AppWorld adapter。 | AppWorld run log 可转换成标准 JSONL。 |
| UNWM-FR-10 | 生成增量报告和可视化。 | 输出 neural-vs-probabilistic 对比图和 markdown 报告。 |

## 8. 非功能需求

| ID | 需求 | 原因 |
|---|---|---|
| UNWM-NFR-1 | Laptop-friendly。 | 项目适合作为本科暑研，不应依赖大规模 GPU。 |
| UNWM-NFR-2 | Opt-in。 | 神经模型默认不开启，避免破坏旧流程。 |
| UNWM-NFR-3 | Deterministic。 | 固定 seed、固定 split，保证可复现实验。 |
| UNWM-NFR-4 | Explainable comparison。 | 任何收益必须相对 baseline、DAG、cascade、unified graph 报告。 |
| UNWM-NFR-5 | Bounded dependency。 | 首版优先使用 PyTorch；避免引入大型训练框架。 |
| UNWM-NFR-6 | Failure-transparent。 | 如果神经模型没有超过概率图，也必须报告原因和边界。 |

## 9. 训练目标

首版多任务损失：

```text
L = lambda_1 CE(next_action)
  + lambda_2 BCE(stability)
  + lambda_3 BCE(segment_boundary)
  + lambda_4 MSE(reuse_value)
```

如果没有人工稳定性标签，可先用弱标签：

```text
stable_t = 1[entropy(P_graph(a|s,p)) <= threshold and support >= k]
boundary_t = 1[position starts a mined subworkflow]
reuse_value_t = saved_steps or compression_gain proxy
```

这让神经模型第一阶段可以从当前概率图和 DAG mining 结果中学习弱监督信号。

## 10. 核心评估指标

### 10.1 预测指标

| 指标 | 目的 |
|---|---|
| Accuracy | 整体下一步工具命中率 |
| Macro recall | 低频工具是否也被召回 |
| Per-tool recall | 找出模型忽略的工具 |
| NLL | 概率分布质量 |
| Brier | 概率校准质量 |
| Conflict gain | state 与 DAG 分歧样本上的收益 |

### 10.2 Workflow 指标

| 指标 | 目的 |
|---|---|
| Stability precision/recall | 稳定位置判断是否可靠 |
| Subworkflow discovery F1 | 子流程边界是否发现准确 |
| Reuse precision | 推荐复用是否正确 |
| Correct step recall | 有多少真实可复用 step 被覆盖 |
| Compression gain | 是否减少 planner decision |
| Net saved steps | 复用收益扣除错误成本后的净收益 |

## 11. 成功标准

最小成功标准：

```text
1. neural model 能跑通 E2E，不破坏已有测试。
2. synthetic smoke test 上输出完整指标和图表。
3. AppWorld 小样本 adapter 能生成标准 Event JSONL。
4. neural model 在至少一个核心指标上超过 cascade 或 unified graph。
5. 如果没有超过，也能给出明确负结果和误差分析。
```

理想成功标准：

```text
1. accuracy 和 macro recall 同时提升。
2. NLL / Brier 改善。
3. conflict subset gain 为正。
4. workflow-level utility 至少不低于当前 cascade。
5. 在 AppWorld dev split 上复现主要趋势。
```

## 12. 主要风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| 数据量不足 | 神经模型过拟合 synthetic | 先做小模型，接 AppWorld，再扩大数据 |
| 弱标签噪声 | stability/boundary 学偏 | 保留概率图指标作为 teacher 和诊断 |
| 解释性下降 | 难以证明研究价值 | 始终与 DAG、熵、互信息、conflict gain 对照 |
| 工程复杂度上升 | 项目偏离可复现目标 | 神经模型 opt-in，默认 pipeline 不变 |
| workflow 指标不提升 | 创新性证据不足 | 把负结果作为边界结论，继续优化数据和标签 |

## 13. 结论

统一神经 workflow 模型是合理的下一阶段，但它必须以小模型、强 baseline、真实 benchmark 和严格指标为前提。

本需求的核心不是“换成深度学习”，而是验证一个更强的科学假设：

```text
agent trace 中存在一个可学习的统一 workflow 表示，
它同时支持预测、稳定性判断、子流程发现和复用收益估计。
```

