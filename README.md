# PAWM: Probabilistic Agent Workflow Modeling

**State–action matrices, workflow graphs, and regularization under finite evidence.**

A trace reaches `clean_data → fit_model → evaluate_model`. Should it continue to `plot_results`, or return to planning after a failure? The action sequence records progress; the execution state determines which continuation makes sense. PAWM models both views, estimates the next-action distribution, and extracts repeated multi-step workflows.

**PAWM 1.0 builds and tests those representations.** Explicit state raises action accuracy from **74.90% to 95.91%**; joint state–prefix conditioning reaches **96.30%**. A dictionary learned from training traces represents **514 held-out steps in 182 units**. State-only still has lower probability loss, and the joint dictionary compresses no further than the cascade. That uneven result supplies the next research question.

**PAWM 1.1 studies which distinctions finite data can support, and how much confidence should survive noisy observations.** A two-stage method selects a state representation, then calibrates its probability strength. In controlled single-signal and XOR tasks, state selection reduces small-sample excess NLL by **89.7% and 84.2%** relative to all-feature models. A separate confidence layer addresses the overconfidence exposed by input corruption.

[1.0: workflow models](#pawm-10--represent-predict-and-recover-workflow-structure) · [1.1: regularization](#pawm-11--regularization-under-finite-evidence) · [Run both studies](#run-and-inspect) · [Research story and proofs](research/state_regularization/synthesis/README.md)

![PAWM 1.0: seven-model action accuracy and held-out dictionary compression.](docs/figures/prediction_and_compression.png)

## PAWM 1.0 — Represent, predict, and recover workflow structure

### 1. Two views of history, two mathematical objects

Let $H_t$ be the observable history before action $A_t$. PAWM extracts an execution state $S_t=\phi(H_t)$ and an action context $P_t=\psi(H_t)$.

**The state–action matrix shares observations across similar situations.** State records task, phase, previous tool, previous error, evidence, and budget bucket. Each row is a probability distribution over actions:

```math
M_{s,a}=q_S(a\mid s),\qquad
M_{s,a}\geq0,\qquad \sum_a M_{s,a}=1.
```

This rectangular matrix describes which action follows a state. It is a behavior model, rather than a state-transition matrix. Pooling histories makes estimation possible; merging situations with different continuations loses information.

**The bounded-prefix DAG preserves action order.** A node pairs a task with an action sequence $u$ of length at most four. An edge appends one action:

```math
(\mathrm{task},u)\longrightarrow(\mathrm{task},u\Vert a).
```

Sequence length increases along each edge, giving an acyclic expansion graph. At prediction time, the model uses the longest observed suffix of the actual history, so the underlying traces can contain retries and loops. Paths in the graph also expose repeated fragments that a previous-tool lookup cannot represent explicitly.

### 2. Joint conditioning retains interactions; backoff handles sparse counts

The pair $Z=(S,P)$ takes the common refinement of the two history partitions: histories share a joint context only when both their state and prefix agree. With $K$ action labels, the smoothed joint estimate is

```math
q_J(a\mid s,p)=\frac{N(s,p,a)+\alpha}{N(s,p)+\alpha K}.
```

PAWM combines this estimate with state, prefix, and global distributions when joint counts are sparse:

```math
\begin{aligned}
q_U(a\mid s,p)
&=\omega_Jq_J(a\mid s,p)+\omega_Sq_S(a\mid s)\\
&\quad+\omega_Pq_P(a\mid p)+\omega_0q_0(a),
\qquad \omega_i\geq0,\quad\sum_i\omega_i=1.
\end{aligned}
```

The weights follow fixed support-based rules. The **cascade** control fits state and prefix models separately and combines their output probabilities. The joint model additionally counts their intersections, retaining interactions that separate outputs can discard. The [XOR counterexample](docs/reading/02_formulation.md#6-why-output-level-fusion-can-lose-interactions) makes that distinction precise. The empirical comparison uses one specified cascade rule.

[Model definitions and costs](docs/reading/03_methods.md) · [History partitions and probability models](docs/reading/02_formulation.md)

### 3. Seven models locate the source of the gain

The reference experiment uses **240 synthetic traces, four hand-authored task templates, and 19 action labels**. The trace-level split is 168 training traces and 72 test traces: **1,199 training steps and 514 test steps**, with seed 13. Every model sees the same split and action vocabulary.

| Model | Accuracy ↑ | Macro recall ↑ | NLL ↓ |
|---|---:|---:|---:|
| Majority | 16.34% | 5.26% | 2.7708 |
| Previous-tool bigram | 74.90% | 70.31% | 0.8782 |
| State-only | 95.91% | 96.92% | **0.4167** |
| Second-order state | 95.72% | 96.86% | 0.4738 |
| Prefix DAG | 86.77% | 92.67% | 0.7967 |
| Fixed cascade | 94.36% | 95.50% | 0.5308 |
| Joint state–prefix | **96.30%** | **97.62%** | 0.4805 |

[Source table](reports/tables/metrics.csv). Macro recall averages recall across action labels. NLL measures the probability assigned to the observed action; lower is better.

Three comparisons explain the result:

- **Execution state supplies most of the predictive gain.** State-only gets **493** steps right against the bigram's **385**. Adding the previous state gives **492**: additional context must justify its estimation cost.
- **Action order carries useful structure.** The prefix DAG gets **446** steps right and provides the paths used for workflow mining.
- **Joint counts matter where the views disagree.** State and DAG disagree on **73** test steps. The cascade gets **44** of these right; joint gets **54**. Joint gains ten correct predictions over cascade and two over state-only, while state-only retains the lowest NLL and Brier loss.

### 4. From repeated paths to a workflow dictionary

One mined fragment appears in **37 training traces**:

```text
clean_data → fit_model → evaluate_model → plot_results
```

Candidate paths are scored using support, conditional probabilities, and logged event status. The top 50 form a fixed training-derived dictionary. On held-out traces, longest exact matches are replaced by one representation unit; unmatched actions remain individual units.

| Dictionary | Covered test steps | Compressed units | Representation reduction |
|---|---:|---:|---:|
| Prefix DAG | 460 / 514 | 193 | 62.45% |
| Cascade | 467 / 514 | 182 | 64.59% |
| Joint state–prefix | 467 / 514 | 182 | 64.59% |

The reduction is $1-U/N$ for $N$ raw steps and $U$ resulting units. Here, 514 steps become 182 units, a **64.59% reduction in representation size**. Internal tool calls still exist, and dictionary storage is excluded from this count.

**The joint model predicts more actions correctly, yet adds no dictionary compression over the cascade.** [Window and forward-proposal analyses](reports/README.md#3-forward-dag-proposals) also examine observed support and the precision–coverage trade-off. Threshold scans on the test split remain exploratory; executed reuse and planning savings require separate measurements.

### 5. The result leaves two distinct mathematical questions

**How much detail can the data estimate?** For fixed fitted predictors on the same population, the log-loss difference decomposes as

```math
\mathcal L_{SP}-\mathcal L_S
=\underbrace{-I(A;P\mid S)}_{\text{information gained}}
+\underbrace{\mathcal E_{SP}-\mathcal E_S}_{\text{change in estimation error}}.
```

Here $\mathcal E_X$ is the expected KL error of the fitted conditional distribution. Refining history retains information, but leaves fewer observations per context. The estimation cost can outweigh the information gain. The 1.0 experiment observes the total loss difference; it does not separately measure these population terms. [Derivation](docs/reading/02_formulation.md#5-why-more-information-may-not-improve-the-fitted-model).

**What information does successful execution need?** Predictive sufficiency, $A\perp H\mid Z$, does not imply sufficiency for a workflow outcome $Y^w$. Predicting `inspect_code` correctly says little about whether a subsequent edit has write permission. The [decision analysis](docs/reading/06_decision_sufficiency.md) formalizes this counterexample and a cost-sensitive reuse rule. The logs supply a concrete next test: **ten of the joint model's 19 errors miss a return to `planner`, all after a failed action**.

Version 1.1 pursues the first question through controlled probability models. Independent workflow outcomes and recovery decisions remain an open line from 1.0.

## PAWM 1.1 — Regularization under finite evidence

**Regularization is a principle for deciding which freedoms the evidence can support:** how finely to divide histories, how many alternatives validation must distinguish, and how strongly to trust a learned probability. The algorithm has **two stages**: state selection, including candidate screening, followed by confidence calibration. Its implementation follows **fit counts → form the penalty shortlist → validate and freeze the state → cache clean/perturbed probabilities → solve one confidence scalar**.

The new experiment isolates the estimation problem. Five independent fair binary fields contain one relevant signal, or a two-bit XOR interaction, plus nuisance fields; actions have 10% intrinsic noise. All 32 feature subsets are available, including the empty projection. Fresh seeds are used across successive studies. The pilot uses a finite test sample. In the subsequent studies, enumeration of the known distribution gives exact population NLL after all model choices are fixed.

**The experimental units remain separate.** The 1.0 results concern steps in 19-action workflow traces. The 1.1 results below concern independent binary decisions. Their NLL values answer different questions and are not a direct version-to-version benchmark.

### 1. State regularization: fewer distinctions, more evidence per distinction

For a fixed state map with $M$ possible states, $K$ actions, $n$ IID training decisions, and add-one probability estimates,

```math
\begin{aligned}
\mathbb E_D R(\widehat q)-H(A\mid H)
&=\underbrace{I(A;H\mid S)}_{\text{information discarded}}
+\mathbb E_D\mathcal E_{\mathrm{est}},\\
0\leq\mathbb E_D\mathcal E_{\mathrm{est}}
&\leq\frac{M(K-1)}{n+1}.
\end{aligned}
```

The bound makes the cost of refinement explicit. Five binary fields create 32 states; the single-signal rule needs only two, and XOR needs four. Removing nuisance distinctions concentrates observations, but removing a required XOR bit destroys the rule. **The aim is to retain the useful interaction at the resolution the sample can support.**

This motivates a penalty on the full conditional parameter count $\mathcal C(\phi)=M_\phi(K-1)$:

```math
\widehat\phi_c\in\arg\min_{\phi\in\Phi}
\left\{\widehat L_{\mathrm{train}}(\phi)
+c\frac{\mathcal C(\phi)}{n}\right\},
\qquad c\in G.
```

Training forms the shortlist of distinct winners over the fixed coefficient grid $G$; validation chooses among them. The theorem applies to a fixed map and explains the penalty's scale. Selection from data has its own error, examined below. The add-one estimates belong to this new study; the original workflow models retain their recorded smoothing and backoff rules.

At **100 training decisions, no added corruption, and 30 seeds per task**, the state selector gives:

| Quantity | Single signal: full → selected | XOR: full → selected |
|---|---:|---:|
| Population NLL | 0.44463 → **0.33739** | 0.44244 → **0.34366** |
| Excess NLL above the task optimum | 0.11955 → **0.01231** | 0.11736 → **0.01857** |
| Excess-NLL reduction | **89.7%** | **84.2%** |
| Across-seed risk standard deviation | 0.02477 → **0.00943** | 0.02039 → **0.01058** |
| Mean conditional parameter count | 32 → **2.27** | 32 → **4.27** |

The same direction extends beyond the clean setting: with uncorrupted inputs, all eight settings containing extra training-label errors have smaller risk increases than the full-feature model. A separate study tests changed nuisance frequencies and worst nuisance groups. The [multidimensional report](research/state_regularization/multidimensional_results.md) and [generalization study](research/state_regularization/expansion_results.md) retain all settings.

**A larger shortlist was tried, and did not help.** Screening creates a precise tension:

```math
R(\widehat f_P)-R(\widehat f_F)
=\underbrace{A_P}_{\text{restriction cost}}
+\underbrace{E_P-E_F}_{\text{change in validation selection error}}.
```

Here $F$ is the full fitted bank, $P$ its shortlist, and each $E$ is the selected model's excess risk above the best model in that pool. Keeping two candidates per visited complexity reduces the possible restriction cost but makes validation choose among more alternatives. Across 300 conditions, Top-2 changes 50 final choices: **14 improve and 36 worsen**. It remains an ablation. Direct full-bank validation is a strong control and shares the observed sample-efficiency thresholds; the specific value of penalty screening is tested through this comparison.

[Proofs and selection analysis](research/state_regularization/synthesis/MATHEMATICS.md) · [State-selection source](src/pawm/state_regularization.py) · [Candidate-expansion record](research/state_regularization/expansion_results.md)

### 2. Confidence regularization: a good clean rule can trust damaged inputs too much

State selection improves estimation, but an input-noise experiment exposes a new failure. For XOR with 100 training records, no additional training-label errors, and 20% input-bit error, selected-state NLL is **0.86059**, versus **0.70896** for the full-feature model. The compact model has learned the clean rule more confidently; corrupted signal bits make that confidence costly. This observation motivates a correction that holds the state and counts fixed.

One scalar contracts the probability vector toward uniform:

```math
q_\lambda(a\mid s)=(1-\lambda)q(a\mid s)+\lambda/K,
\qquad
\lambda_\beta\in\arg\min_{0\leq\lambda\leq1}
\{(1-\beta)C(\lambda)+\beta P(\lambda)\}.
```

$C$ and $P$ are clean and perturbed validation losses; $\beta$ specifies their weighting. Perturbed losses enumerate the prescribed input flips. The same validation budget is reused after state selection, and final risks are evaluated only after both choices are frozen.

With cached correct-label probabilities $p_j$, normalized weights $w_j$, and $d_j=1/K-p_j$, the scalar objective satisfies

```math
L''(\lambda)=\sum_jw_j\frac{d_j^2}{(p_j+\lambda d_j)^2}\geq0.
```

The problem is convex. Endpoint derivatives identify boundary solutions; an interior optimum is bracketed by bisection. **Twenty iterations give an interval narrower than one millionth.** For $\lambda\lt1$, action rankings are preserved: the correction changes probability strength while retaining the base model's predicted action.

For **XOR, 1,000 training decisions, no additional training-label errors, and 30 seeds**, the prespecified equal-mixture objective gives:

| Evaluation | Selected state | State + confidence control | Change |
|---|---:|---:|---:|
| Clean inputs | 0.329453 | 0.379124 | +0.049670 |
| 20% input-bit error | 0.881495 | **0.698531** | **−0.182964** |
| Equal mixture | 0.605474 | **0.538828** | **−0.066646** |
| Excess above the shared-predictor mixture optimum | 0.068626 | **0.001979** | **97.12% reduction** |

The mixture optimum is for one predictor without an environment label. The corrupted-input gain is about **3.7 times** the clean-input cost in this setting. Across all 12 prespecified mixture settings, state selection plus confidence control beats the full-feature model with the **same calibration procedure** in every setting. Against state selection alone, it improves ten settings, ties one, and increases NLL by 0.000018 in one.

![PAWM 1.1: clean-risk cost and perturbed-risk benefit of confidence control.](research/state_regularization/confidence_study/figures/confidence_tradeoff.png)

There is also a local explanation for the direction of the trade-off. For a matched binary predictor with clean error 0.1 and rule-reversal probability $\delta$, the clean-risk cost begins at second order in $\lambda$, while the corrupted-risk benefit begins at first order. The [derivation](research/state_regularization/synthesis/reading/confidence_theory.md) explains why moderate shrinkage can buy substantially more robustness than it costs in clean probability quality.

[Full confidence results](research/state_regularization/confidence_results.md) · [Confidence solver](src/pawm/confidence_regularization.py) · [Complete trade-off paths](research/state_regularization/tradeoff_results.md)

### 3. Give the trade-off a probability scale, then test it independently

A coefficient curve needs an interpretation that survives a change of reference noise. Let $\delta$ be the probability that the reference perturbation reverses the underlying decision rule. If the perturbed environment has mixture weight $\beta$, the effective reversal probability is $u=\beta\delta$.

For independent input-bit flips with probability $\rho$,

```math
\delta_{\mathrm{single}}=\rho,\qquad
\delta_{\mathrm{XOR}}=2\rho(1-\rho).
```

A binary symmetric channel attenuates predictive contrast by $1-2u$; uniform shrinkage attenuates it by $1-\lambda$. For a base predictor matching the clean conditional probabilities, these operations agree at

```math
\boxed{\lambda^*=2u},\qquad 0\leq u\leq\frac12.
```

**The horizontal axis and theoretical slope follow from the channel before observing the curves.** A separate experiment uses 30 fresh seeds per task/size group and three reference noise strengths. For each fitted model, coefficients are compared across reference channels at equal $u$. Averaged over positive tested exposures, the mean within-fit range is **0.00011–0.00035** across the four task/size groups. Finite-sample coefficients can differ from the ideal line; their consistency across equivalent channels is the quantity tested here.

![PAWM 1.1: independently tested alignment under effective rule-reversal probability.](research/state_regularization/mechanism_study/figures/channel_invariance.png)

[Channel derivation and conditions](research/state_regularization/synthesis/reading/tradeoff_mechanism.md) · [Independent test protocol](research/state_regularization/mechanism_protocol.json) · [Mechanism experiment source](src/pawm/tradeoff_mechanism.py)

### 4. Statistical efficiency and computational cost answer different questions

| Dimension | Recorded result | Comparison and meaning |
|---|---|---|
| Sample efficiency | Target excess NLL reached at **300 / 1,000** records instead of **3,000 / 3,000** | Single signal / XOR on the tested sample-size grid; direct validation shares this state-selection benefit |
| Small-sample stability | Risk standard deviation falls by **61.9% / 48.1%** | Selected versus full-feature states at 100 records without added corruption |
| Validation work | **3 candidates instead of 32**; median total time **56.17 ms instead of 135.99 ms** | Screened versus direct validation, five fields and 1,000 training/validation records each |
| Confidence convergence | **20 bisections**, bracket width below $10^{-6}$ | Global solution structure for the convex scalar problem; base count fitting has no iterative optimizer |
| Six-weight calibration path | **10.58 ms instead of 18.47 ms**, identical coefficients | Shared versus rebuilt probability caches, at 1,000 training and 100 validation records |

The sample-efficiency target is mean excess NLL at most 0.01, sustained at all larger tested sizes. Timings come from separate local runs. The computational gains have identifiable sources: fewer candidates compete on validation, and the confidence path reuses its predictions.

Full subset training still costs $O(n(d+1)2^d)$ for $d$ binary candidate fields and fixed action count. Shortlist validation costs at most $O(mL(d+K))$ for $m$ validation records and $L$ candidates. Once a state with $s$ fields is selected, deployment costs $O(s+K)$ and confidence control adds one stored scalar. [Cost analysis](research/state_regularization/synthesis/MATHEMATICS.md#5-the-complete-procedure-and-its-cost).

## Run and inspect

Python 3.10+, CPU only. No API key, GPU, model download, or external dataset is required; the recorded experiments used Python 3.14.3. From the repository root:

```sh
python -m venv .venv
# Activate .venv using your shell, then:
python -m pip install -e ".[dev]"
python -m pytest -q
```

**Reproduce PAWM 1.0.** Keep generated data and outputs in a separate directory:

```sh
python -m pawm.cli run --n-traces 240 --seed 13 --data-dir outputs/baseline/data --output-dir outputs/baseline
python experiments/verify_reference.py --output-dir outputs/baseline
```

JSONL and CSV input are supported. The checked-in reference contains **22 CSV tables, all seven models' prediction distributions, 13 diagnostic figures, and four reports**. [Baseline reproduction guide](experiments/README.md).

**Run the PAWM 1.1 studies.** The new algorithms have separate entry points; the original CLI remains available:

```sh
python experiments/run_state_regularization.py --output-dir outputs/regularization
python experiments/run_confidence.py --output-dir outputs/confidence
python experiments/run_tradeoff_mechanism.py --output-dir outputs/mechanism
```

Use fresh output directories. [All seven study runners, figure commands, and independent timings](research/state_regularization/synthesis/REPRODUCE.md) are documented together. The [research path](research/state_regularization/synthesis/RESEARCH_PATH.md) follows how each result changed the next question; the [44-entry evidence index](research/state_regularization/synthesis/EVIDENCE.csv) connects conclusions to protocols and tables.

## Read the project as two research stages

| Question | PAWM 1.0 | PAWM 1.1 increment |
|---|---|---|
| What is being modeled? | [Problem and scope](docs/01_problem.md), [data and trace schema](data/README.md) | [Finite-evidence research story](research/state_regularization/synthesis/STORY.md), [PDF report](research/state_regularization/synthesis/PAWM-research-story.pdf) |
| What are the mathematical objects? | [State, prefix, and joint distributions](docs/reading/02_formulation.md) | [Estimation bound, selection regret, convex calibration, and channel matching](research/state_regularization/synthesis/MATHEMATICS.md) |
| How are they implemented and tested? | [Seven models and workflow methods](docs/reading/03_methods.md), [evaluation protocol](docs/reading/04_evaluation.md), [full results](reports/README.md) | [Algorithms and reproduction](research/state_regularization/synthesis/REPRODUCE.md), [all study records](research/state_regularization/README.md) |
| How did the questions develop? | [Original research development](docs/05_research_development.md), [related work](docs/07_related_work.md) | [Successive hypotheses, counterexamples, and revisions](research/state_regularization/synthesis/RESEARCH_PATH.md) |
| What remains open? | [Workflow-outcome sufficiency](docs/reading/06_decision_sufficiency.md), [execution and recovery](docs/reading/08_future_work.md) | Estimating decision-relevant noise from limited logs; deciding when one confidence scalar must become several structural modes |

Version **1.0.0** preserves the original workflow baseline; **1.1.0** records the regularization extension. The original source files and reference results remain intact, with the original homepage retained in [README.v1.0.md](README.v1.0.md). The release audit reproduces all **23 numerical artifacts byte for byte** and records **275 passing tests**. [Compatibility checks](research/state_regularization/synthesis/BASELINE_COMPATIBILITY.md) · [1.1 release notes](docs/releases/v1.1.0.md) · [Version history](CHANGELOG.md).
