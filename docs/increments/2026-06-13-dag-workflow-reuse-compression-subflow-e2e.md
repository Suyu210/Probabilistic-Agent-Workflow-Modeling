# 增量需求：基于 DAG 图模型的 workflow 复用、流程压缩与子流程发现 E2E

日期：2026-06-13  
状态：已实现、已测试、已生成 E2E 结果  
范围规则：保留已有 baseline 和已有 DAG next-action prediction 逻辑不变，在其上新增 workflow-mining 层。

## 1. 新需求定义

本增量需求把 DAG 图模型从“下一步动作预测模型”扩展为“workflow 结构挖掘模型”。新增目标包括：

| 目标 | 要回答的问题 | 输出 |
|---|---|---|
| workflow 复用 | 当前 trace prefix 之后，能否直接复用一段多步工具序列？ | `dag_workflow_reuse.csv` |
| 流程压缩 | 能否把重复工具调用片段压缩成 macro workflow unit？ | `dag_compression_summary.csv` |
| 子流程发现 | 哪些高频、稳定、成功率高的动作路径值得保存为 reusable subworkflow？ | `dag_subworkflows.csv` |

这说明 DAG 方法的定位不只是提高 next-tool accuracy，而是发现 agent 行为轨迹中可复用、可压缩、可解释的流程结构。

## 2. 第一性原理

DAG 方法的核心原理是：

> 重复出现的动作序列如果具有高支持度和低分支熵，就具有可压缩性；可压缩的稳定片段可以被抽象为 reusable workflow。

因此它关注的不是单点状态决策：

```text
P(a_t | s_t)
```

而是动作历史前缀中的流程结构：

```text
P(a_t | task_type, suffix_k(p_t))
```

其中：

```text
p_t = (a_0, a_1, ..., a_{t-1})
```

一个候选子流程定义为 DAG 中的一条路径：

```text
pi = (a_i, a_{i+1}, ..., a_j)
```

如果它满足：

```text
support(pi) >= m
min_step_probability(pi) >= theta
success_rate(pi) high
```

则它可以成为可复用 workflow 候选。

## 3. 数学度量

### 3.1 子流程支持度

```text
support(pi) = number of occurrences of pi in training traces
trace_support(pi) = number of traces containing pi
```

`support` 衡量重复次数，`trace_support` 衡量跨任务实例的泛化程度。

### 3.2 路径稳定性

对长度为 L 的路径：

```text
pi = (a_1, a_2, ..., a_L)
```

内部延续稳定性定义为：

```text
min_step_probability(pi)
  = min P(a_{r+1} | task_type, a_1, ..., a_r)
```

注意：这里不把第一个动作的 task prior 计入内部稳定性。原因是 reusable subworkflow 的入口动作可以由外部状态或上游模型决定，DAG 子流程发现更关心“进入片段之后是否稳定延续”。

### 3.3 路径概率

```text
path_probability(pi)
  = product_r P(a_{r+1} | task_type, a_1, ..., a_r)
```

它衡量整段路径连续走对的概率。

### 3.4 流程压缩

若一个子流程长度为：

```text
|pi| = L
```

原始执行需要 L 个决策单元。压缩为一个 macro 后，单位数变为 1，因此单次成功复用节省：

```text
saved_steps_per_use = L - 1
```

对测试集整体：

```text
compression_ratio = compressed_units / raw_steps
compression_gain = 1 - compression_ratio
```

### 3.5 workflow 复用质量

在线复用时，DAG 从当前 prefix 贪心向前展开一段 macro。评价为：

```text
reuse_precision = correct_reuses / proposals
correct_step_recall = correctly_covered_steps / raw_steps
false_reuse_rate = wrong_reuses / proposals
```

这里必须同时看 precision 和 recall。只看 precision 会让模型倾向于极少复用，只看 recall 会让模型过度冒险。

## 4. E2E 架构

```mermaid
flowchart TD
  A["Raw agent traces"] --> B["State abstraction and examples"]
  B --> C["Train/test split by trace"]
  C --> D["Existing baselines unchanged"]
  C --> E["DAGWorkflowModel"]
  E --> F["DAG next-action metrics"]
  E --> G["Mine reusable subworkflows"]
  E --> H["Evaluate online DAG macro reuse"]
  G --> I["Dictionary-style process compression"]
  F --> J["metrics and DAG tables"]
  G --> K["dag_subworkflows.csv"]
  H --> L["dag_workflow_reuse.csv"]
  I --> M["dag_compression_summary.csv"]
  K --> N["DAG workflow reuse E2E report"]
  L --> N
  M --> N
```

新增模块：

```text
src/agent_flow_miner/workflow_mining.py
```

新增核心函数：

| 函数 | 作用 |
|---|---|
| `mine_reusable_subworkflows()` | 从 DAG 路径中挖掘 reusable subworkflow 候选 |
| `recommend_dag_workflow()` | 从当前 prefix 贪心展开可复用 macro |
| `evaluate_dag_workflow_reuse()` | 在测试 trace 上评估在线复用 precision/recall/compression |
| `dag_workflow_reuse_curve()` | 扫描阈值，形成复用和压缩 trade-off 曲线 |
| `compress_with_subworkflows()` | 使用挖出的候选对子流程做字典式压缩评估 |

## 5. E2E 输出

新增表格：

| 文件 | 含义 |
|---|---|
| `outputs/tables/dag_subworkflows.csv` | 子流程候选、支持度、路径概率、成功率、价值分 |
| `outputs/tables/dag_workflow_reuse.csv` | 不同阈值下的在线 DAG macro 复用效果 |
| `outputs/tables/dag_compression_summary.csv` | 使用候选子流程做流程压缩的摘要 |

新增图：

| 文件 | 含义 |
|---|---|
| `outputs/figures/dag_reuse_compression.png` | 阈值下 reuse precision、correct step recall、compression gain 的取舍 |
| `outputs/figures/dag_subworkflow_discovery.png` | Top 子流程候选及其价值分 |

新增报告：

```text
outputs/increments/dag_workflow_reuse_e2e_report.md
```

## 6. 本次运行结果

运行命令：

```powershell
python -m agent_flow_miner.cli run
```

数据规模：

| 项 | 数值 |
|---|---:|
| events | 1713 |
| train examples | 1199 |
| test examples | 514 |

### 6.1 DAG 在线 workflow 复用

按 `net_saved_steps` 选择的最佳阈值为：

```text
threshold = 0.70
```

结果：

| 指标 | 数值 |
|---|---:|
| proposals | 135 |
| correct reuses | 101 |
| reuse precision | 0.748 |
| correct step recall | 0.570 |
| compression gain | 0.374 |
| net saved steps | 158 |

解释：DAG 在阈值 0.70 时不是最保守的方案，但在“复用数量”和“错误风险”之间取得了更高的净收益。阈值 0.80 precision 上升到 0.943，但 correct step recall 下降到 0.128，说明过高阈值会牺牲大量可复用机会。

### 6.2 字典式流程压缩

使用挖出的 50 个子流程候选，对测试集做非重叠贪心压缩：

| 指标 | 数值 |
|---|---:|
| raw steps | 514 |
| compressed units | 193 |
| macro uses | 139 |
| covered step rate | 0.895 |
| mean macro length | 3.309 |
| compression ratio | 0.375 |
| compression gain | 0.625 |

解释：从流程结构角度看，DAG 发现的子流程可以覆盖测试集中约 89.5% 的步骤，并把 514 个原始步骤压缩为 193 个 macro/singleton 单元。这说明 DAG 在 workflow 复用、流程压缩、子流程发现上具有明确价值，即使它不是 next-tool prediction 上最强的模型。

### 6.3 Top 子流程候选

| Task | Sequence | Length | Trace Support | Min Step Prob. | Success Rate |
|---|---|---:|---:|---:|---:|
| data_analysis | clean_data -> fit_model -> evaluate_model -> plot_results | 4 | 37 | 0.773 | 0.973 |
| research | extract -> verify -> synthesize -> final | 4 | 38 | 0.767 | 0.947 |
| data_analysis | load_data -> clean_data -> fit_model -> evaluate_model | 4 | 37 | 0.773 | 0.919 |
| coding | planner -> inspect_code -> edit_code -> run_tests | 4 | 40 | 0.735 | 0.850 |
| customer_service | planner -> lookup_account -> search_catalog -> update_record | 4 | 40 | 0.761 | 0.775 |

## 7. 结论

本次新增需求的核心结论是：

> DAG 方法的独特优势不在于单步预测一定超过状态模型，而在于它可以把 agent trace 中重复、稳定、成功率较高的动作路径抽象成 reusable subworkflow，从而支持 workflow 复用、流程压缩和子流程发现。

这也进一步强化了项目的方法论结论：

> AI Agent 研究首先要定义问题和目标。next-action prediction、稳定性判断、workflow 复用、流程压缩不是同一个评价目标；DAG 的价值必须用 workflow-level benchmark 来衡量。

因此，项目当前形成了两层评价：

| 层次 | 核心问题 | 核心指标 |
|---|---|---|
| next-action prediction | 下一步工具是否预测正确？ | accuracy、macro recall、per-tool recall |
| workflow mining | 是否发现可复用、可压缩、可泛化的流程片段？ | reuse precision、correct step recall、compression gain、subworkflow support |

## 8. 验收状态

| 验收项 | 状态 |
|---|---|
| 不改变已有 baseline | 已完成 |
| 新增 DAG workflow-mining 层 | 已完成 |
| 输出子流程发现表 | 已完成 |
| 输出在线复用曲线 | 已完成 |
| 输出流程压缩摘要 | 已完成 |
| 生成新增图表 | 已完成 |
| 生成 E2E 增量报告 | 已完成 |
| 单元测试与 E2E smoke test | `12 passed` |
