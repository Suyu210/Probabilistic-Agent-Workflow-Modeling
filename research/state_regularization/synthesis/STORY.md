# PAWM: regularization under finite evidence

From state complexity and selection error to confidence control

PAWM v1.1.0 · Research synthesis · 2026-10-07

## 1. Starting point: why did more information produce poorer probabilities?

PAWM 1.0 models tool-use workflows through states, action prefixes, and joint conditional distributions. After a history reaches “clean data, fit a model, evaluate the model,” the next step might be plotting, or a return to planning after an execution failure. Action order describes progress; execution state supplies the conditions for continuation or recovery.

In the original experiment, next-action accuracy rose from 95.91% for the state model to 96.30% for the joint state–prefix model, while probability loss increased from 0.4167 to 0.4805. The joint model predicted two more actions correctly than the state model, yet added no workflow-dictionary compression benefit over the cascade. This uneven result motivated the next study: **why can retaining more history make probability estimates worse?**

The two studies use different experimental units. Version 1.0 uses 240 synthetic traces and 19 actions to study sequence prediction and dictionary reuse. The new study isolates independent, single-step decisions and analyzes the algorithm on an enumerable state distribution. The seven models from 1.0, workflow graphs, dictionary, and reference experiment remain intact; the new experiments run through separate entry points.

The RRSI paper argues that repeatedly adding and selecting system structure under limited feedback can accumulate changes driven by noise. Its relevance here is the requirement that degrees of freedom be supported by evidence. PAWM makes this question concrete through two objects that can be analyzed: how much information a state partition retains, and how much confidence a probability estimate expresses. The present study concerns finite-state probability models and does not adopt that paper's system-evolution framework. [1]

The organizing principle is that **regularization matches a model's distinctions, selection capacity, and confidence to the evidence available.** A state partition determines how many situations the model can distinguish. Candidate screening determines how many alternatives finite validation data must adjudicate. Confidence determines how strongly the model trusts the patterns it retains. Each freedom can exceed what the evidence supports, and restricting each too strongly has a cost.

The resulting implementation has two stages: select a sufficient, compact state representation, then adjust probability strength for a specified perturbation objective. Candidate screening belongs to the first stage. Three forms of freedom organize the explanation; two stages constitute the algorithm.

## 2. State regularization: every distinction needs sample support

Let H denote the observable history before an action, and A the next action. A state representation S = φ(H) places different histories in the same class. Pooling histories can share observations when their differences do not matter for the next action. It loses predictive information when it removes a necessary interaction.

For a fixed representation with M states and K actions, the conditional distribution has C(φ) = M(K−1) free parameters. Estimate it with add-one smoothing of training counts:

```math
\widehat{q}(a\mid s)=\frac{N_{s,a}+1}{N_{s}+K}.
```

Evaluation uses population negative log-likelihood R(q). Relative to the optimal risk available from the full history, the excess risk has an exact decomposition:

```math
R(\widehat{q})-H(A\mid H)=I(A;H\mid S)+\mathcal{E}_{\mathrm{est}}.
```

The first term is information lost by merging histories into states. The second is the KL error in estimating the conditional probabilities. This is the first regularization trade-off: compression reduces the estimation burden but may discard information genuinely needed for prediction. For a representation fixed in advance, independent and identically distributed samples, and add-one estimates, there is also the bound

```math
0\leq\mathbb{E}_{D}[\mathcal{E}_{\mathrm{est}}]\leq\frac{M(K-1)}{n+1}.
```

The proof uses the cross-entropy identity and the reciprocal expectation of a binomial count. It turns the caution against unchecked degrees of freedom into a relation among state count, sample size, and estimation risk, and supplies a scale for the complexity penalty. The bound applies to a fixed representation. A representation selected from the same training data introduces selection error and cannot inherit the bound directly.

The algorithm first constructs a penalty path on training data, then uses independent validation data to choose one of its models:

```math
\widehat{\phi}_{c}\in\arg\min_{\phi\in\Phi}\left[\widehat{L}_{D}(\phi)+\frac{c\,C(\phi)}{n}\right].
```

The coefficient grid is fixed before each experiment. Candidates include all 32 subsets of five binary features, including the empty representation. Each coefficient supplies a candidate, and validation chooses the final representation. Direct validation of all 32 models provides the necessary comparison. Every method uses the same add-one smoothing.

## 3. First exploration: simplicity must preserve necessary relationships

The controlled data contain two latent signal bits and three irrelevant bits. In the single-signal task, the first signal determines the action. In the XOR task, both signals are necessary; neither is sufficient alone. The action is independently flipped with probability 10%. Each input is generated before the action label.

The tasks test complementary requirements: removing redundant information and retaining interactions. Their purpose is to separate information loss from estimation error, rather than to measure real workflow outcomes.

The pilot used five seeds and training sizes of 100, 300, and 1,000. With three irrelevant features added and 100 training observations, the results were:

| Method | Single-signal NLL | XOR NLL |
|---|---:|---:|
| Fixed coarse state | 0.3407 | 0.7017 |
| All five features | 0.4443 | 0.4346 |
| Regularized state selection | 0.3413 | 0.3417 |
| Direct validation selection | 0.3420 | 0.3403 |

The coarse state worked for the single signal but approached random guessing on XOR. Regularization retained the necessary interaction while avoiding the small-sample burden of the full model. This supported selective state compression, but direct validation was already close and sometimes slightly better. The next question was therefore more specific: what does penalty-based screening add to ordinary validation selection?

## 4. Selection itself needs regularization

The next experiment used validation sizes of 20, 100, and 500, training sizes of 100 and 1,000, and 30 fresh seeds. After selecting a model, it enumerated all 32 contexts to compute exact population risk. This removed test-sampling error while retaining variation from training and validation.

Across the 12 settings, the regularized method selected a smaller model on average in every setting and had slightly lower mean risk in 11. Four setting-specific paired intervals excluded zero. Compactness was the more consistent benefit; the prediction differences needed explanation.

Let F be the full fitted bank and P the penalty-screened pool. Their selected-model risk difference decomposes exactly as

```math
R(\widehat{f}_{P})-R(\widehat{f}_{F})=A+E_{P}-E_{F}.
```

A is the oracle risk lost by excluding candidates. E_P and E_F are the costs of validation choosing imperfectly within the two pools. Screening has a net benefit only when the reduction in validation selection error exceeds the exclusion cost. Regularization now acts on the choice process as well as the model's parameters: more candidates create both more opportunities for genuine improvement and more opportunities for noise to win.

For example, with the single signal, 100 training observations, and 20 validation observations, the three means were 0.000455, 0.008433, and 0.015449, yielding a net improvement of 0.006561 NLL. Screening incurred a small restriction cost but substantially reduced selection error.

A natural follow-up was Top-2: retain one additional candidate at each visited complexity to reduce premature exclusion. Expanding the pool cannot increase its oracle risk, but can make validation selection harder. Among 300 new conditions, Top-2 reduced restriction cost only twice, and neither case changed the final model. The final representation changed 50 times: risk improved in 14 and worsened in 36.

**This extension did not become the default method.** It sharpened the question: expanding a search space does not necessarily improve the final choice under finite validation data. Regularization includes restraint over search freedom, and that restraint must also be assessed for its exclusion cost. The Top-2 implementation, complete results, and counterexamples remain as an ablation; the original penalty-screened method remains the main algorithm.

## 5. The main algorithm's strengths and a new weakness

The next evaluation examined sample efficiency, changes in irrelevant-feature frequencies, and errors in training labels. The benefits share a mechanism: concentrating finite observations on states that matter for the action.

With no additional perturbation and 100 training observations, the all-feature model had 32 parameters, while the regularized models averaged 2.27 for the single signal and 4.27 for XOR. Relative to the all-feature model, excess NLL fell by 89.7% and 84.2%, and standard deviation across seeds fell by 61.9% and 48.1%.

On a separate, fixed sample-size grid, reaching mean excess NLL of 0.01 and staying below that threshold at subsequent grid points required 300 and 1,000 training observations for regularization, respectively. The all-feature model required 3,000 for both tasks. Direct validation reached the same thresholds as regularization, attributing this benefit primarily to appropriate representation selection.

| Evaluation dimension | Observation | Mechanism |
|---|---|---|
| Changes in irrelevant-context frequencies | Screened models retained low risk | Less dependence on irrelevant subdivisions |
| Random training-label errors | Risk increased less than for the all-feature model in all eight noisy settings | More observations shared within states |
| Validation computation | With five features and 1,000 training and validation records each: 56.17 ms versus 135.99 ms | Validation evaluates fewer candidates |
| Misread necessary inputs | Risk rose substantially in some conditions | Learning the clean rule accurately can also produce greater confidence |

The last row prompted the next change in direction. For XOR with 100 training observations and a 20% input-error rate, state regularization had NLL 0.86059, compared with 0.70896 for the all-feature model. State selection had retained the correct rule, but its confidence became excessive when the input itself was corrupted.

Let a_f be the model's probability for the action indicated by the observed rule, and p_ρ the effective action-error rate after perturbation. For a fixed model, the risk increase satisfies

```math
R_{\rho}(f)-R_{0}(f)=(p_{\rho}-0.1)\,\mathbb{E}\left[\log\frac{a_{f}}{1-a_{f}}\right].
```

The log odds explain the effect: the same weakening of a rule penalizes a highly confident model more. A sufficient representation answers what the model knows, but does not automatically determine how much it should trust that knowledge when inputs deteriorate. Regularization therefore extends from state space to probability space, retaining the selected state while studying confidence separately.

## 6. A second regularization layer: how much should sufficient information be trusted?

Keep the state representation and all counts fixed, and introduce one shared coefficient:

```math
q_{\lambda}(a\mid s)=(1-\lambda)q(a\mid s)+\frac{\lambda}{K},\qquad 0\leq\lambda\leq1.
```

The coefficient minimizes a weighted objective combining clean validation loss C and loss P under a prespecified input perturbation. Validation labels are unchanged. Enumerating the four binary flip masks computes the empirical perturbation expectation exactly. This adds no independent validation observations and does not refit the model counts.

With correct-action probabilities p_j and cached weights w_j, the objective's second derivative is

```math
L''(\lambda)=\sum_{j}\frac{w_{j}(1/K-p_{j})^{2}}{[p_{j}+\lambda(1/K-p_{j})]^{2}}\geq0.
```

This is a one-dimensional convex problem. Endpoint derivatives determine whether the optimum is no shrinkage or a uniform distribution; otherwise bisection finds the derivative's zero. Twenty bisections reduce the coefficient bracket width below 10⁻⁶. For λ below 1, action-probability rankings remain unchanged; the improvement concerns probability quality.

An ideal binary model explains why such a small modification can help. When the clean correct-action probability is 0.9, the clean-risk cost of small shrinkage begins at second order, while the benefit under a rule-reversal probability δ begins at first order:

```math
C(\lambda)-C(0)=\frac{8}{9}\lambda^{2}+O(\lambda^{3}).
```

```math
\left.\frac{dR_{\rho}}{d\lambda}\right|_{\lambda=0}=-\frac{32}{9}\delta.
```

Under the prespecified objective weighting clean and perturbed environments equally, the two-stage method improved on the original state model in 10 of 12 settings, tied in one, and increased risk by only 0.000018 in one. Paired intervals excluded zero for eight improvements. Giving the all-feature model the same calibration still left the two-stage method better in all 12 settings.

XOR with 1,000 observations and no additional training-label error provides a concrete example:

| Probability risk | Original state model | State selection and confidence control |
|---|---:|---:|
| Clean input | 0.329453 | 0.379124 |
| 20% input error | 0.881495 | 0.698531 |
| Fixed equal-weight mixture | 0.605474 | 0.538828 |
| Mixture excess risk | 0.068626 | 0.001979 |

Perturbed risk fell by 20.76% and mixture excess risk by 97.12%, with the clean-risk cost shown alongside them. Mixture excess risk subtracts the optimum achievable by one predictor when environment identity is unknown, rather than the average of two optima obtained with that identity known.

## 7. Regularization strength needs an interpretable trade-off


A benefit at one weight does not explain a whole path. The next study distinguished calibration preference β from the actual perturbed-environment fraction γ, varying them separately so that a design assumption would not be mistaken for the deployment environment.

For a fixed model, both losses are convex in λ. Two optimality inequalities show that increasing β cannot decrease the selected clean validation loss or increase the selected perturbed validation loss. At a moving interior optimum, the marginal relation is

```math
\frac{dP}{dC}=-\frac{1-\beta}{\beta}.
```

At β = 0.25, the marginal exchange is one unit of additional clean loss for three units of reduced perturbed loss. At β = 0.5, the two losses have equal weight. This is a property of the objective, independent of the shape observed in a particular dataset.

Six weights were fixed before the experiment, and all 240 empirical paths satisfied this ordering. In all 20 actual mixture settings without additional training-label error, β = γ attained the lowest mean risk among the six candidate weights. Finite-sample population-risk paths still had local departures; the complete records are retained.

![The full clean-risk and perturbation-risk path](../tradeoff_study/figures/confidence_path.png)

Figure 1. Mean paths across thirty fresh seeds. Labels on the right indicate β; stars mark the prespecified validation-loss budget rule. Dashed lines are the mathematical curves under ideal conditional probabilities.


Allowing clean validation NLL to increase by at most 0.01 supplies one operating rule: choose the largest β on the fixed grid that stays within the budget. All 240 choices met the validation budget, and 211 also met the same population-risk budget. This threshold expresses a use preference; it does not determine the mechanism under study.

## 8. The mechanism of strength: matching attenuation of the decision signal

β expresses preference, while perturbation strength ρ is the error probability of each input bit. How do they jointly determine the loss of predictive signal? Let δ be the probability that reference noise reverses the decision rule, and set u = βδ. Then u is the effective probability of rule reversal in the mixture environment.

For the single signal, δ = ρ. For XOR, the rule changes only when exactly one signal bit flips, so δ = 2ρ(1−ρ). The same input-error rate therefore damages the tasks differently. Comparing them through u puts that damage on a common event-probability scale.

Symmetric binary noise multiplies the difference between class probabilities by 1−2u. Uniform confidence shrinkage multiplies the same difference by 1−λ. For a base predictor matched to the clean conditional probabilities, equating the two gives

```math
\lambda^{*}=2u=2\beta\delta,\qquad 0\leq u\leq\frac{1}{2}.
```

This relation follows from signal attenuation, without fitting a slope, and does not depend on the particular intrinsic error e as long as e is below 1/2. Regularization here has a concrete meaning: retain predictive strength consistent with the current information quality. In linear-algebra terms, the binary symmetric channel and the shrinkage operator both have eigenvalue 1 in the uniform direction; their eigenvalues in the contrast direction are 1−2u and 1−λ, respectively.

For symmetric confusion among K actions, every nonuniform direction attenuates at the same rate, giving λ = Ku/(K−1) for u at most (K−1)/K. Asymmetric channels can introduce bias, and distinct structural modes can attenuate at different rates. One shared coefficient then cannot represent the entire channel exactly. The general convex trade-off still holds.

To test the common scale, a separate experiment used fresh seeds 600–629, five fixed u values, and reference error rates of 10%, 20%, and 30%. Every β was computed as u/δ before observing the results. The 120 base models produced 1,800 predictors.

| Task and training size | Mean range of λ across three reference channels at fixed u | Maximum range |
|---|---:|---:|
| Single signal, 100 | 0.000111 | 0.004834 |
| Single signal, 1,000 | 0.000351 | 0.003842 |
| XOR, 100 | 0.000259 | 0.001940 |
| XOR, 1,000 | 0.000154 | 0.000984 |

Only positive u values enter this table, so the zero-perturbation point does not artificially lower the average difference. Each row covers 30 seeds and four positive u values. Equal effective rule damage corresponded to very similar shrinkage strengths.

![An independent mechanism test on a common probability scale](../mechanism_study/figures/channel_invariance.png)

Figure 2. The horizontal axis is defined in advance by channel probabilities; the gray line has fixed slope 2. The lower panels compare reference channels within the same fitted model to assess consistency.

Stability across channels and exact agreement with the theoretical coefficient are different properties. At u = 0.1, the ideal coefficient is 0.2, but means with 1,000 training observations were 0.1878 for the single signal and 0.1838 for XOR. Even at zero u, mean calibration shrinkage was about 0.024–0.026. Base estimation and finite validation still introduce bias, without disrupting the cross-channel consistency observed in this study.

## 9. The final algorithm and its benefits

The final method retains two interpretable controls.

1. Fit the prespecified state projections on training data and retain a small candidate pool along the complexity-penalty path.
2. Select the base representation by validation loss, then freeze the state map and counts.
3. Cache clean and perturbed probabilities for the fixed model and solve the convex shrinkage problem at a prespecified β. When a trade-off path is needed, reuse the cache across weights.
4. Compute independent test risk or exact population risk only after every choice is fixed. Deployment retains the final state model and one coefficient.

State and confidence selection reuse the same validation records sequentially. The fixed-representation bound and finite-candidate validation bound do not automatically combine into a risk guarantee for the complete procedure. Fixed protocols and fresh seeds evaluate that complete procedure here.

| Dimension | Increment established in this study |
|---|---|
| Probability generalization | State screening reduces the estimation burden of redundant subdivisions; the confidence layer accommodates clean/perturbed mixtures |
| Sample efficiency | Controlling state count reaches the excess-risk target earlier on the tested sample-size grid |
| Robustness | Training-record errors and prediction-input errors are distinguished and explained through information sharing and probability shrinkage, respectively |
| Stability | Small-sample risk variation falls; paths are stable across channels at equal effective rule-reversal rates |
| Optimization convergence | The confidence layer is a one-dimensional convex problem with a direct bisection-accuracy guarantee |
| Computation | Screening reduces candidate validation; the full trade-off path shares a probability cache |

The shared cache for six weights computes 400 probabilities, compared with 2,100 when each cache is rebuilt, a reduction of 80.95%. With 1,000 training observations, median calibration time was 10.58 ms for the shared path versus 18.47 ms for separate rebuilding; all six coefficients were identical. In the preceding study, the added calibration for a single weight took about 4.49 ms. Deployment adds one scalar.

Costs remain distinct by stage. Fitting every subset of d binary features costs O(n(d+1)2ᵈ); exponential search remains. Screened validation evaluates only L candidates. For a B-weight confidence path, caching costs O(m(s+K)), scalar solving costs O(Bm log(1/ε)), and final prediction remains O(s+K).

## 10. What changed, what remains, and the next mathematical question

The problem developed through three substantive steps after 1.0. Combining more information led to asking which subdivisions are worth estimating. Adding candidates led to examining restriction cost and validation selection error together. Learning a sufficient rule led to asking how much confidence to retain when that rule is disturbed.

The Top-2 failure, the cost in clean log loss, and theoretical curves fixed independently of the measured results all inform the final method: **use state selection to control representation freedom, and channel attenuation to explain confidence strength.** Refusing to fit blindly becomes three concrete questions: does a new state retain enough information, do additional candidates justify their selection error, and do stronger probabilities have reliable inputs behind them?

The theoretical contribution is a connected argument whose components can be proved and computed. The algorithmic contribution is a two-stage procedure that preserves the original model, together with a shared-cache solver. The experimental contribution is a sequence of fixed protocols, independent seeds, complete comparisons, counterexamples, and mechanism-consistency checks. Standard information-theoretic identities, the add-one estimation bound, convexity, and symmetric-channel formulas are not presented as new mathematical theorems. The exploratory contribution lies in how they jointly explain and improve the PAWM problem.

The current data provide controlled evidence about mechanisms. The next focused questions are how to estimate decision-relevant noise channels from limited real workflow logs, and when one confidence coefficient should become several structural modes. Workflow execution success and next-action probability remain different objectives; the execution-outcome questions from 1.0 remain open.

PAWM v1.1.0 adds this research to the preserved 1.0 implementation and reference experiment. Of the 76 original release files, 74 retain their recorded contents. The root README now presents the incremental release, with the original archived as README.v1.0.md; package metadata changes only the version from 0.1.0 to 1.1.0. The original experiment is reproduced separately. The mathematical note, research history, and evidence index below document the new release.

## Reading and verification

| Material | Purpose |
|---|---|
| [MATHEMATICS.md](MATHEMATICS.md) | Assumptions, propositions, proofs, algorithm, and complexity |
| [RESEARCH_PATH.md](RESEARCH_PATH.md) | Questions, expectations, results, and changes in direction across experiments |
| [EVIDENCE.csv](EVIDENCE.csv) | Conditions, values, and source files supporting the main conclusions |
| [REPRODUCE.md](REPRODUCE.md) | Verification of original functionality and entry points for research reproduction |
| [BASELINE_COMPATIBILITY.md](BASELINE_COMPATIBILITY.md) | Preservation of 1.0 files and functionality |
| [README.md](README.md) | Research entry point for project readers |

[1] Peng Xia et al. *RRSI: Regularized Recursive Self-Improvement of Agent Harnesses*. arXiv:2609.24972v2, 2026. Pages 1–3 of this version inform the research motivation; its benchmark results are not used as evidence for PAWM. [Paper](https://arxiv.org/abs/2609.24972v2)

Original baseline results are in the [PAWM 1.0 results table](../../../reports/tables/metrics.csv). Complete protocols and tables for each research stage remain in the [research directory](../README.md).
