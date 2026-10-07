# PAWM: Probabilistic Agent Workflow Modeling

**State–action matrices, prefix graphs, and joint conditional models for tool-use workflows.**

A trace reaches `clean_data → fit_model → evaluate_model`. Should it continue to `plot_results`, or return to planning after a failure? The action sequence captures progress; the execution state determines which continuations are plausible.

PAWM studies how to represent that distinction, estimate the next-action distribution, and recover repeated multi-step structure. It builds three mathematical objects—a **state–action matrix**, a **bounded-prefix DAG**, and a **joint state–prefix model**—then tests what their predictions contribute to a workflow dictionary.

On the reference synthetic experiment, explicit state raises next-action accuracy from **74.90% to 95.91%** over a previous-tool baseline. Joint conditioning reaches **96.30%**. A dictionary mined from training traces represents **514 held-out steps in 182 units**. The comparisons below show where each gain comes from, and why the best classifier does not produce the best probability estimates or additional compression.

[Methods](docs/03_methods.md) · [Results and data tables](reports/README.md) · [Mathematical analysis](docs/02_formulation.md) · [Run the experiment](#run-the-experiment)

![Seven-model action accuracy and held-out workflow dictionary compression.](docs/figures/prediction_and_compression.png)

## 1. Represent the Situation and the Sequence

Let $H_t$ be the observable history before action $A_t$. PAWM extracts two views: a state $S_t=\phi(H_t)$ and an action context $P_t=\psi(H_t)$.

**The state–action matrix pools similar situations.** State records task, phase, previous tool, previous error, evidence, and budget bucket. Each row estimates a distribution over actions:

$$
M_{s,a}=q_S(a\mid s),\qquad M_{s,a}\geq0,\qquad \sum_a M_{s,a}=1.
$$

This is a rectangular behavior model: it describes what action follows a state in the logs. It is not a state-transition matrix. Pooling histories makes estimation possible; merging situations with different continuations loses predictive information.

**The prefix DAG preserves action order.** Its nodes pair a task with an action sequence $u$ of length at most four. An edge appends one action:

$$
(\mathrm{task},u)\longrightarrow(\mathrm{task},u\Vert a).
$$

Edges increase sequence length, giving an acyclic expansion graph. Prediction uses the longest observed suffix of the actual history, so traces can still contain retries and loops. Unlike a one-step lookup, this graph also exposes repeated paths that can become workflow candidates.

## 2. Condition Jointly, Then Back Off When Counts Are Sparse

State and sequence divide the same history space in different ways. The pair $Z=(S,P)$ takes their common refinement: two histories share a joint context only when both their state and prefix agree.

PAWM estimates the jointly conditioned action distribution from smoothed counts, $q_J(a\mid s,p)=[N(s,p,a)+\alpha]/[N(s,p)+\alpha K]$, where $K$ is the action vocabulary size. To avoid relying entirely on sparse contexts, it interpolates with state, prefix, and global estimates:

$$
q_U(a\mid s,p)=
\lambda_Jq_J(a\mid s,p)+\lambda_Sq_S(a\mid s)
+\lambda_Pq_P(a\mid p)+\lambda_0q_0(a),
\qquad \sum_i\lambda_i=1.
$$

The nonnegative weights follow fixed support-based rules. A **cascade** provides the control: it fits state and prefix models separately, then combines their output distributions. The joint model adds counts indexed by both coordinates, allowing interactions that separate outputs can discard. The [XOR counterexample](docs/02_formulation.md#6-why-output-level-fusion-can-lose-interactions) makes that distinction precise; the experiment tests one specified cascade, not every possible fusion rule.

## 3. Seven Models Locate the Source of the Gain

The reference run uses **240 traces, 19 actions, and four hand-authored task templates**: 168 traces for training and 72 for testing, giving 1,199 training steps and 514 test steps. Every model uses the same split and action vocabulary.

| Model | Accuracy ↑ | Macro recall ↑ | NLL ↓ |
|---|---:|---:|---:|
| Majority | 16.34% | 5.26% | 2.7708 |
| Previous-tool bigram | 74.90% | 70.31% | 0.8782 |
| State-only | 95.91% | 96.92% | **0.4167** |
| Second-order state | 95.72% | 96.86% | 0.4738 |
| Prefix DAG | 86.77% | 92.67% | 0.7967 |
| Fixed cascade | 94.36% | 95.50% | 0.5308 |
| Joint state–prefix | **96.30%** | **97.62%** | 0.4805 |

[Source table](reports/tables/metrics.csv). Macro recall averages recall across tool labels; NLL evaluates the probability assigned to the observed action.

The comparisons answer three different questions:

- **Does execution context matter?** State-only gets **493** steps right against the bigram's **385**. Adding the previous state gives **492**: more context alone is not enough.
- **Does action order matter?** The prefix DAG gets **446** steps right against the bigram's **385**, and exposes multi-step paths that a previous-tool model cannot represent explicitly.
- **Does joint conditioning help where the two views disagree?** State and DAG disagree on **73** test steps. The cascade gets **44** of these right; joint gets **54**. Overall, joint gains ten correct predictions over cascade and two over state-only.

## 4. Turn a Repeated Path into a Workflow Dictionary

One mined fragment appears in **37 training traces**:

~~~text
clean_data → fit_model → evaluate_model → plot_results
~~~

Candidate paths are scored by support, conditional probabilities, and logged event status. The top 50 candidates form a fixed dictionary. On held-out traces, longest exact matches are replaced by one representation unit; unmatched actions remain individual units.

| Dictionary | Covered test steps | Compressed units | Representation reduction |
|---|---:|---:|---:|
| Prefix DAG | 460 / 514 | 193 | 62.45% |
| Cascade | 467 / 514 | 182 | 64.59% |
| Joint state–prefix | 467 / 514 | 182 | 64.59% |

For $N$ raw steps and $U$ resulting units, the reduction is $1-U/N$; here, $1-182/514=64.59\%$. Internal tool calls still exist, and dictionary storage is not included in this count.

**The joint model predicts more actions correctly, yet produces no extra dictionary compression.** Separate [window and forward-proposal analyses](reports/README.md#3-forward-dag-proposals) examine support in observed traces and the precision–coverage trade-off.

## 5. The Next Question: What Information Does Reuse Need?

The ranking changes with the target. Joint has the highest classification accuracy, while state-only has the lowest NLL and Brier loss. For fixed fitted models evaluated on the same population, the standard log-loss decomposition is

$$
\mathcal L_{SP}-\mathcal L_S
=\underbrace{-I(A;P\mid S)}_{\text{information gained}}
+\underbrace{\mathcal E_{SP}-\mathcal E_S}_{\text{change in estimation error}}.
$$

Here $\mathcal E_X$ is the expected KL error of the fitted conditional distribution. Finer contexts retain more information but leave fewer observations per context; estimation, smoothing, and approximation can offset the information gain. The population terms are not separately measured in this experiment. [Derivation](docs/02_formulation.md#5-why-more-information-may-not-improve-the-fitted-model).

Changing from action prediction to workflow execution poses a further problem: predictive sufficiency, $A\perp H\mid Z$, does not imply sufficiency for a workflow outcome $Y^w$. Always choosing `inspect_code` correctly says little about whether the subsequent edit has write permission. The [decision analysis](docs/06_decision_sufficiency.md) formalizes this counterexample and derives a cost-sensitive reuse rule.

The logs also suggest a concrete test case. **Ten of the joint model's 19 errors miss a return to `planner`, all after a failed action.** The next experiment needs independent workflow outcomes and recovery cases, alongside next-action labels. That would test whether a representation supports a successful reuse decision as well as a plausible continuation.

**Scope of the evidence.** These are offline results from one seed and four synthetic template families. Threshold scans use the test split and remain exploratory. Compression measures representation size; executable reuse, measured planning savings, and cross-benchmark generalization remain open questions.

## Run the Experiment

Python 3.10+; the recorded run uses Python 3.14.3 on CPU. No API key, GPU, model download, or external dataset is needed.

~~~sh
python -m venv .venv
# Activate .venv using your shell, then:
python -m pip install -e ".[dev]"
python -m pytest -q
python -m pawm.cli run --n-traces 240 --seed 13
python experiments/verify_reference.py --output-dir outputs
~~~

The CLI writes generated data to `data/raw` and `data/processed`, then tables, figures, and four reports to `outputs/`. The checked-in reference contains **22 CSV tables, all seven models' prediction distributions, and 13 diagnostic figures**. JSONL and CSV input are both supported. [Reproduction guide](experiments/README.md).

## Read Further

| Question | Document |
|---|---|
| What problem motivates the models? | [Problem and scope](docs/01_problem.md) |
| How do history partitions, information, and probability estimates relate? | [Mathematical formulation](docs/02_formulation.md) |
| How are all seven models and workflow algorithms implemented? | [Methods and computational costs](docs/03_methods.md) |
| What do the split, metrics, and thresholds measure? | [Evaluation protocol](docs/04_evaluation.md) |
| How did the comparisons change the research question? | [Research development](docs/05_research_development.md) |
| When is a representation sufficient for a reuse decision? | [Decision sufficiency](docs/06_decision_sufficiency.md) |
| How does this connect to workflow memory and temporal abstraction? | [Related work](docs/07_related_work.md) |
| Which outcome, neural-model, and execution experiments remain? | [Future work](docs/08_future_work.md) |
| What is the event schema, and how are traces constructed? | [Data](data/README.md) |
