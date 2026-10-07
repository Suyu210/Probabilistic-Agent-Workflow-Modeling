# PAWM: Probabilistic Agent Workflow Modeling

**From representing workflow history to deciding how much of it finite evidence can support.**

PAWM studies how observable history determines the next tool action. Version **1.1.0** develops the project in two distinct stages: a frozen workflow-modeling baseline, followed by a mathematical study of state and confidence regularization. Each retains its own questions, experiments, and results.

## Research stages

| | PAWM 1.0 — frozen baseline | PAWM 1.1 — regularization research |
|---|---|---|
| Central question | How do execution state and action order support prediction and repeated workflow structure? | Which distinctions deserve separate estimates, and how confident should those estimates remain under input noise? |
| Mathematical analysis | State–action matrix, prefix DAG, joint distribution, information–estimation decomposition | Finite-sample estimation bound, validation selection regret, convex confidence shrinkage and channel attenuation |
| Algorithm | Seven predictors, workflow mining, dictionary compression | State selection followed by one-scalar confidence control |
| Experimental unit | Steps within 240 synthetic workflow traces; 19 action labels | Independent binary decisions with known single-signal and XOR mechanisms |
| Main outcome | State improves action prediction; joint conditioning improves accuracy but not probability loss or dictionary compression | Compact states reduce estimation burden; confidence control makes the clean/perturbed trade-off explicit |
| Full account | [Frozen 1.0 README](https://github.com/Suyu210/Probabilistic-Agent-Workflow-Modeling/blob/v1.0.0/README.md) | [Regularization study](research/state_regularization/synthesis/README.md) |

The extension is a separate research study, with its own controls. Its binary-decision NLL values are evaluated within that study; the 1.0 workflow experiment remains the reference for the original functionality.

## PAWM 1.0: the established workflow baseline

A trace reaches `clean_data → fit_model → evaluate_model`. The action sequence records progress; the execution state determines whether the next step should be plotting or recovery. PAWM 1.0 represents both views and tests their contribution to next-action prediction and a reusable workflow dictionary.

Its probability estimates already use count smoothing and support-based backoff. The later confidence layer adds an explicitly optimized response to input uncertainty.

On the fixed reference split of 1,199 training steps and 514 test steps:

- Explicit state raises accuracy from **74.90% to 95.91%** over the previous-tool baseline.
- Joint state–prefix conditioning reaches **96.30%**, while NLL changes from the state model's **0.4167 to 0.4805**.
- Cascade and joint dictionaries both represent **514 held-out steps in 182 units**: better classification does not add compression in this experiment.

![PAWM 1.0: action prediction and workflow dictionary compression.](docs/figures/prediction_and_compression.png)

[Original mathematical formulation](docs/reading/02_formulation.md) · [All seven models](docs/reading/03_methods.md) · [Complete reference results](reports/README.md) · [Workflow decision sufficiency](docs/reading/06_decision_sufficiency.md)

**The question carried forward:** why can preserving more information produce poorer probability estimates? The regularization study develops this question. Workflow execution outcomes and reliable multi-step reuse remain separate questions from 1.0.

## PAWM 1.1: regularization under finite evidence

**Regularization matches the model's distinctions, selection capacity, and confidence to the evidence available.** The research proceeds through three increments below. The resulting algorithm has two stages: state selection, whose shortlist also controls validation competition, followed by confidence calibration.

### 1. State selection: make each distinction justify its sample cost

The information–estimation decomposition from 1.0 is developed into a finite-sample bound. For a fixed state map with `M` states and `K` actions, add-one estimates give

```math
\mathbb{E}_D R(\widehat q)-H(A\mid H)
=I(A;H\mid S)+\mathbb{E}_D\mathcal{E}_{\mathrm{est}},
\qquad
0\leq\mathbb{E}_D\mathcal{E}_{\mathrm{est}}\leq\frac{M(K-1)}{n+1}.
```

This motivates a training penalty proportional to conditional-probability parameter count. Validation then selects from the penalty shortlist. The fixed-map bound explains the penalty's scale; the adaptive selection procedure is examined separately through restriction cost and validation regret.

At 100 training records without added corruption, selected states reduce excess NLL by **89.7% / 84.2%** relative to all five features in the single-signal / XOR tasks. Direct validation is a strong control and reaches the same observed sample-efficiency thresholds. Expanding the shortlist to Top-2 changes 50 of 300 final choices: 14 improve and 36 worsen. That extension remains an ablation.

[State and selection analysis](research/state_regularization/synthesis/MATHEMATICS.md) · [Candidate-expansion results](research/state_regularization/expansion_results.md) · [Multidimensional evaluation](research/state_regularization/multidimensional_results.md)

### 2. Confidence control: learning the rule does not fix trust under noise

Input corruption exposes a new weakness: a compact model can learn the clean rule well and become overconfident when the relevant inputs are misread. The added layer freezes its state and counts, then calibrates one scalar:

```math
q_\lambda(a\mid s)=(1-\lambda)q(a\mid s)+\lambda/K,
\qquad
\lambda_\beta\in\arg\min_{0\leq\lambda\leq1}
\{(1-\beta)C(\lambda)+\beta P(\lambda)\}.
```

Here `C` and `P` are clean and perturbed validation losses. The objective is convex; bisection resolves an interior optimum to an interval narrower than one millionth in 20 iterations.

For XOR with 1,000 training records and no added training-label errors:

| Evaluation | Selected state | State + confidence control |
|---|---:|---:|
| Clean-input NLL | 0.329453 | 0.379124 |
| NLL at 20% input-bit error | 0.881495 | 0.698531 |
| Prespecified equal-mixture NLL | 0.605474 | 0.538828 |

The table retains the clean-risk cost alongside the perturbed-risk gain. Across all 12 prespecified mixed-environment settings, the two-stage method also beats the all-feature model with the same confidence calibration.

[Confidence experiment and controls](research/state_regularization/confidence_results.md) · [Complete trade-off paths](research/state_regularization/tradeoff_results.md)

### 3. Channel mechanism: give regularization strength a probability scale

Let `delta` be the probability that a reference perturbation reverses the underlying decision rule, and let `u = beta * delta` be the effective reversal probability. A binary symmetric channel attenuates the class contrast by `1 - 2u`; uniform confidence shrinkage attenuates it by `1 - lambda`. For a matched clean base,

```math
\lambda^*=2u,\qquad 0\leq u\leq\frac{1}{2}.
```

The scale and slope follow from the channel before observing results. A separate study uses 30 fresh seeds per task/size group and three reference noise strengths. At the same positive `u`, the mean within-fit coefficient range is **0.00011–0.00035** across the four groups. Finite-sample coefficients need not equal the ideal line; their cross-channel consistency is measured separately.

![PAWM 1.1: independent channel-invariance test.](research/state_regularization/mechanism_study/figures/channel_invariance.png)

The full six-weight path also reuses probability calculations. At 1,000 training records, shared calibration takes **10.58 ms versus 18.47 ms** for rebuilding the caches, with identical coefficients. State-subset training still has exponential dependence on the number of candidate fields.

[Channel mechanism](research/state_regularization/synthesis/reading/tradeoff_mechanism.md) · [Proofs and computational cost](research/state_regularization/synthesis/MATHEMATICS.md) · [How the questions and methods changed](research/state_regularization/synthesis/RESEARCH_PATH.md)

[Mathematical reading editions](research/state_regularization/synthesis/reading/README.md) · [Version 1.1 release notes](docs/releases/v1.1.0.md) · [Version history](CHANGELOG.md)

## Read and reproduce each stage

| Stage | Narrative and evidence | Reproduction |
|---|---|---|
| PAWM 1.0 | [Frozen overview](https://github.com/Suyu210/Probabilistic-Agent-Workflow-Modeling/blob/v1.0.0/README.md), [results](reports/README.md), [original research development](docs/05_research_development.md) | [Baseline experiment](experiments/README.md) |
| PAWM 1.1 | [Full research story](research/state_regularization/synthesis/STORY.md), [PDF](research/state_regularization/synthesis/PAWM-research-story.pdf), [44-entry evidence index](research/state_regularization/synthesis/EVIDENCE.csv) | [Separate study runners](research/state_regularization/synthesis/REPRODUCE.md) |

The original seven predictors, workflow mining, CLI, and reference results remain available. The `v1.0.0` tag remains fixed. Of its 76 files, 74 retain their exact Git content; the original homepage is preserved in [README.v1.0.md](README.v1.0.md), and the package version is updated to `1.1.0`. The original experiment reproduces all 23 numerical artifacts byte for byte, and all **275 tests pass**. [Compatibility checks](research/state_regularization/synthesis/BASELINE_COMPATIBILITY.md).

The next focused research question is how to estimate a decision-relevant noise channel from limited workflow logs, and when one confidence scalar must give way to several structural modes.
