# PAWM research path: from state complexity to attenuation of the probability signal

PAWM v1.1.0 collects the following research increments while retaining the original 1.0 algorithms and reference experiment. The [archived 1.0 README](../../../README.v1.0.md) records that starting point.

The starting point was a probabilistic model that could already predict tool actions and represent workflow fragments. The questions that followed became progressively more focused: how much history should be retained? Can finite validation data choose an appropriate state representation? When inputs become unreliable, should the learned probabilities retain their original confidence?

The regularization principle connecting these questions is that every retained degree of freedom needs information to support it. The study examines the granularity of state partitions, the candidate pool presented to finite validation data, and the distance of predicted probabilities from a uniform distribution. The first two are views of the same state-selection algorithm. The final implementation consists of two stages: state selection and confidence shrinkage.

The research did not follow a predetermined sequence of successful changes. Expanding the candidate pool failed to improve the original method, and input perturbations exposed a weakness in state screening. These results explain both the later addition of confidence control and the need to interpret it through the action of a noise channel.

The account below follows the order in which the questions arose. Stable identifiers in [EVIDENCE.csv](EVIDENCE.csv) locate the numerical evidence; mathematical derivations and measured results are identified separately. Different stages use different fresh seeds and should not be combined into a single prospectively designed experiment.

## 0. The starting point: workflow probability models work, but their representations need explanation

PAWM 1.0 is fixed at `38560bdbfdc5c635421f4c607dc09e77ecc1d4be`. Its reference data come from four manually specified synthetic workflow templates: 240 traces, 1,713 events, and 19 action classes. Training and test data are separated by trace, with 168 and 72 traces, respectively. The seven original models, workflow graphs, fragment mining, and reuse metrics remain as a complete baseline.

The state model achieves test accuracy of 95.91%, compared with 96.30% for the joint state–prefix model; their NLL values are 0.4167 and 0.4805. Better accuracy did not bring better probability quality. Dictionary compression represents 514 action units with 182 units. This measures representation size; actual execution-time or token savings have not been measured.

These results establish a working prototype and leave a more fundamental question: **which distinctions in history support prediction, and are they worth estimating separately from finite data?** The next study therefore turns to independent decisions with controlled ground truth, preserves the original interfaces, and studies state representation itself.

Evidence PAWM-B01–B03: [reference experiment](../../../reports/reference_run.json), [seven-model results](../../../reports/tables/metrics.csv), [compression records](../../../reports/tables/fusion_compression_summary.csv).

## 1. First increment: test whether more history actually supplies more information

The initial hypothesis has two sides. If added history fields are irrelevant to the action, finer states disperse the observations. If the action depends on an interaction between two conditions, excessive simplification loses necessary information.

Single-signal and XOR mechanisms test both sides. Inputs are independent binary variables generated before the action, which has 10% intrinsic noise. Four methods are compared: retain only the first condition, retain every field, select by a complexity penalty and validation, or select directly by validation. Candidates include every feature subset, at most 32, so greedy search cannot hide the XOR representation.

The pilot uses seeds 0–4, training sizes of 100, 300, and 1,000, 500 validation observations, and 2,000 test observations. It supplies either two or five fields, giving 60 conditions. All state probabilities use add-one smoothing. The penalty is parameter count divided by training size, and validation chooses the coefficient.

With five fields and 100 training observations:

| Mechanism | Fixed coarse-state NLL | All-field NLL | Regularized NLL | Direct-validation NLL |
|---|---:|---:|---:|---:|
| Single signal | .3407 | .4443 | .3413 | .3420 |
| XOR | .7017 | .4346 | .3417 | .3403 |

Regularization uses an average of 2.4 parameters for the single signal and 4 for XOR, compared with 32 for either full model. Removing irrelevant subdivisions helps, provided interactions survive. Direct validation nevertheless performs slightly better on XOR. The pilot supports representation selection without attributing its benefit specifically to the penalty.

The fixed-representation risk decomposition explains the trade-off: information lost by simplification is conditional mutual information, while the probability-estimation bound grows with state count. The next question therefore changes from whether to select states to what penalty screening adds to direct validation.

Evidence PAWM-S01–S04: [pilot report](../pilot_results.md), [summary by condition](../pilot/summary.csv), [fixed-representation analysis](../theory.md). Results are fixed at `2eb5e5a`.

## 2. Second increment: remove evaluation noise before interpreting small selection gains

Five seeds and a finite test set cannot reliably distinguish close methods. For the single signal with 1,000 training observations and seed 2, for example, the regularized-minus-direct-validation difference is +0.000298 on the finite test set but −0.000235 in exact population risk. Test sampling changes the direction of the comparison.

The supplementary experiment keeps the algorithm, smoothing, and coefficient grid unchanged. It uses fresh seeds 100–129, training sizes of 100 and 1,000, and validation sizes of 20, 100, and 500, giving 360 paired conditions. Models are selected first; all 32 contexts and two action outcomes are then enumerated to compute exact population NLL. This removes test-sampling error while retaining training and validation error.

Across the 12 settings, regularization selects fewer parameters on average in every setting and has lower mean risk in 11. Only four setting-specific paired intervals lie entirely below zero. Nor is there a uniform pattern that less validation makes the penalty more useful. The count of favorable means alone does not establish a general advantage.

For the single signal with 100 training and 20 validation observations, mean NLL is .343623 for regularization and .350184 for direct validation; mean parameter counts are 3.33 and 6.07. This specific advantage calls for an explanation rather than more experiments of the same kind.

Evidence PAWM-V01–V03: [protocol](../validation_protocol.json), [exact-risk comparison](../validation_study/comparison.csv), [results](../validation_results.md). Protocol commit `9a51024`; results commit `92a351d`.

## 3. Third increment: separate two opposing effects behind better selection

This step adds a mathematical diagnostic to the preceding experiments; it does not draw another sample. Let $F$ be the full fitted bank and $P$ the models retained by the penalty path. Their selected-model risk difference is exactly

```math
R(\widehat{f}_{P})-R(\widehat{f}_{F})=A+E_{P}-E_{F},
```

where $A\geq0$ is the cost of excluding useful candidates, and $E_{P},E_{F}\geq0$ are the selection errors caused by finite validation within the two pools. Screening helps when it reduces selection error enough to offset the exclusion cost.

The preceding single-signal setting gives

```math
0.000455+0.008433-0.015449=-0.006561.
```

The diagnostics also distinguish two failure modes. With seed 100, 100 training observations, and 500 validation observations, the .003111 difference comes entirely from candidate restriction. With seed 126, 100 training observations, and 100 validation observations, both methods choose eight-parameter models, yet their population NLL values are .374889 and .353937. In the latter case, restriction cost is zero: the failure is validation selection within the retained pool.

**Keeping only the lowest-training-loss representation at each complexity can discard a useful alternative too early.** This concrete diagnosis motivates the next algorithmic experiment, without establishing in advance that a larger pool will improve the final choice.

Evidence PAWM-D01–D04: [selection-error analysis](../selection_theory.md), [risk decompositions by run](../validation_study/diagnostics.csv), [raw counterexample metrics](../validation_study/metrics.csv).

## 4. Fourth increment: retaining more candidates does not justify replacing the original method

Top-2 retains the two lowest-training-loss models at each complexity visited by the original penalty path. It tests whether a small expansion can reduce exclusion cost without increasing validation selection error too much.

The experiment uses fresh seeds 200–229, training sizes of 50, 100, 300, 1,000, and 3,000, and a fixed validation size of 100, giving 300 paired conditions. In addition to the original distribution, it changes the occurrence probability of each of the three irrelevant fields from .5 to .8 and evaluates the largest risk among the eight irrelevant-feature groups.

Relative to the original method, Top-2 has lower mean risk on the original distribution in **three of ten settings, the same risk in one, and higher risk in six**. Expansion reduces exclusion cost in only 2/300 conditions, and neither changes the final model: validation does not select the newly available better model. Overall, it changes 50 choices, with risk falling in 14 and rising in 36.

The inclusion $P_{1}\subseteq P_{2}$ guarantees that restriction cost cannot increase. However, it does not control the second term in

```math
R(\widehat{f}_{2})-R(\widehat{f}_{1})=(A_{2}-A_{1})+(E_{2}-E_{1}).
```

The experiment does not support the hypothesis that retaining a few more candidates improves the original method. Top-2 remains an ablation, and the original penalty screening remains the main method.

This stage also clarifies which benefits are shared. Reaching the prespecified excess-NLL target of .01 requires 300/1,000 observations for state selection in the single-signal/XOR tasks, compared with 3,000/3,000 for the all-feature model. Direct validation reaches the same thresholds, making this a common benefit of representation selection. With 1,000 validation observations, the original screened method evaluates three candidates rather than 32, reducing median total runtime on the measured machine by 58.7%. Training the full bank retains exponential complexity.

Lower prediction risk does not imply recovery of the minimal structure. Even with 3,000 training observations, the original method has mean parameter counts of 12.67/13.20, above the 2/4 needed by the two mechanisms. A fixed-size validation set can still retain unnecessary distinctions.

Evidence PAWM-X01–X06: [complete negative results](../expansion_results.md), [paired comparison](../expansion_study/comparison.csv), [sample efficiency](../expansion_study/sample_efficiency.csv), [separate timing study](../expansion_runtime/runtime_summary.csv). Protocol commit `7527e17`; results commit `3f22254`.

## 5. Fifth increment: return to the main method and distinguish two kinds of noise

After candidate expansion fails to resolve the problem, the study examines the conditions under which the original method helps. Does removing irrelevant states improve small-sample accuracy, estimation variability, and noise tolerance together?

This stage uses seeds 300–329, training sizes of 100 and 1,000, and 100 validation observations. Additional training-label error and deployment-input error independently take rates of 0, .1, and .2. Each model is first selected using clean validation records and then evaluated under input perturbation. There are 360 fitting conditions, 36 settings, and 5,400 result rows.

With 100 training observations and no additional error, regularization reduces excess NLL by **89.7%/84.2%** relative to the all-feature model in the single-signal/XOR tasks. Standard deviation across seeds falls by **61.9%/48.1%**, and mean parameter counts drop from 32 to 2.27/4.27. With clean inputs, all eight settings containing additional training-label error have a smaller risk increase.

Deployment-input error produces the opposite pattern: risk increases more than for the all-feature model in all 24 nonzero input-perturbation settings. For XOR with 100 observations and 20% input error, regularized NLL is .86059, compared with .70896 for the all-feature model. Learning the clean rule more accurately can also mean being more confidently wrong when that rule is disturbed.

This does not show that the state representation should become more complex again. It identifies another degree of freedom: **the representation determines which information enters the model; the extremity of its probabilities determines how much the model trusts that information.** The next step therefore holds states and counts fixed and studies probability shrinkage alone.

Evidence PAWM-R01–R05: [multidimensional results](../multidimensional_results.md), [comparisons by setting](../robustness_study/comparison.csv), [noise-mechanism analysis](../robustness_theory.md). Protocol commit `ce32482`; results commit `6a8e1cf`.

## 6. Sixth increment: add only one confidence coefficient

The selected state model receives the correction

```math
q_{\lambda}=(1-\lambda)q+\lambda/K.
```

The hypothesis is that moderate shrinkage can exchange a small cost in clean probability quality for a larger benefit under input perturbation. The objective gives equal weight to clean validation loss and prespecified perturbed validation loss. Enumerating input flips computes the empirical expectation using the same 100 validation records. Controls include clean-data calibration, the all-feature model with the same calibration, and direct validation with the same calibration.

This stage uses seeds 400–429, continues the preceding training-size and label-error grids, and fixes reference input error at .2. It produces 360 fits, 7,560 deployment evaluations, and 2,520 mixture evaluations.

Relative to the original state model, the 12 fixed mixture settings contain **ten improvements, one tie, and one small deterioration**. All 12 improve on the all-feature model with the same calibration. In the four settings without additional label error, mixture excess risk falls by 87.67%–97.12%. The corresponding cost is higher clean-input risk in 11 settings and a tie in one. Two settings also retain unfavorable mean comparisons against calibration after direct validation.

One fit for XOR with 100 observations and 20% additional label error selects the empty state. The confidence layer can adjust existing probabilities but cannot recover necessary information already discarded by the first stage. This case makes the responsibilities of the two stages explicit.

The convex scalar objective explains the simple solver. In the ideal model, the clean-risk increase starts at second order and the perturbed-risk decrease at first order. Every interior solution reaches coefficient bracket width below $10^{-6}$ after 20 bisections. All fitted coefficients are below 1, preserving the action ranking of each base model; the improvements concern probability quality and NLL.

This stage establishes the two-stage method of state selection plus confidence shrinkage. It also raises a new question: why use equal weights, and how should different requirements for clean probability quality and perturbation tolerance be expressed?

Evidence PAWM-C01–C07: [confidence results](../confidence_results.md), [mixture comparison](../confidence_study/mixture_comparison.csv), [convex-optimization derivation](../confidence_theory.md), [computation](../confidence_runtime/runtime_summary.csv). Protocol commit `12f29cf`; results commit `1d2cdbc`.

## 7. Seventh increment: separate trade-off preference from the actual environment

Let $\beta$ be the perturbation weight in the calibration objective and $\gamma$ the actual perturbed-environment fraction in evaluation. Comparisons must hold $\gamma$ fixed, rather than give every method its own most favorable environment.

The main experiment fixes six weights, $\beta=0,.1,.25,.5,.75,1$, at `ae25731`. It uses seeds 500–529, training sizes of 100 and 1,000, label-error rates of 0 and .2, and 100 validation observations. It also evaluates input error .3, beyond the calibration reference. There are 240 base fits, 1,920 predictors, and 9,600 mixture evaluations.

Theoretically, weighted optima of two fixed empirical NLL functions form an ordered trade-off: increasing $\beta$ cannot reduce clean empirical loss or increase perturbed empirical loss. All 240 paths satisfy this relation. Population risk nevertheless has local clean-risk decreases on 17 paths and local perturbed-risk increases on 28. Ordering of the empirical objective does not remove finite-validation error.

In all 20 actual mixture settings without additional label error, $\beta=\gamma$ attains the lowest mean risk among the six candidates; including label error gives 34/40. This describes the fixed candidates after evaluation, rather than selecting deployment parameters using population risk. As an operating example, a clean-validation NLL budget of .01 satisfies the empirical constraint in all 240 selections, but the population constraint in only 211.

In the implementation, six weights share one probability cache, reducing prediction calls from 2,100 to 400. All six coefficients are identical to those obtained by rebuilding each cache. With 1,000 training observations, total runtime falls from 62.45 ms to 52.84 ms. Reusing computation supplies the efficiency gain without changing the statistical objective.

The path now displays a trade-off, but a parameter curve alone does not explain the algorithm. The next question is therefore: **is there a common probability scale that remains meaningful across tasks and reference perturbation strengths?**

Evidence PAWM-T01–T06: [trade-off report](../tradeoff_results.md), [path diagnostics](../tradeoff_study/path_diagnostics.csv), [comparisons in the same environment](../tradeoff_study/mixture_comparison.csv), [shared-cache timing](../tradeoff_runtime/runtime_summary.csv).

## 8. Eighth increment: explain the path through the probability of rule reversal

Let $\delta$ be the probability that reference noise reverses the decision rule, and define effective reversal probability $u=\beta\delta$. For the single signal, $\delta=\rho$; for XOR, $\delta=2\rho(1-\rho)$. The channel and rule determine these mappings in advance, without fitting a slope or rescaling the horizontal axis from observed results.

A symmetric binary channel multiplies the probability contrast by $1-2u$; uniform shrinkage multiplies it by $1-\lambda$. A base model matched to the clean conditional probabilities therefore gives

```math
\lambda^{*}=2u.
```

This interprets confidence control as matching attenuation of the decision signal. A symmetric multiclass channel also admits a one-coefficient representation. Channels with distinct attenuation directions or bias require a richer operator structure.

The mechanism protocol, `ef95474`, is frozen separately before numerical analysis of the main experiment. It uses fresh seeds 600–629, training sizes of 100 and 1,000, and reference input-error rates of .1, .2, and .3. Five $u$ values are fixed, and weights are calculated as $\beta=u/\delta$. All 15 points for each base model are fixed before evaluation. The experiment produces 120 fits, 1,800 result rows, and 600 cross-channel comparisons.

At the four positive $u$ values, the mean within-model range of shrinkage coefficients across channels is only .000111–.000351 across the four task/sample-size settings. The corresponding mean range of mixture NLL is .00000373–.00001760. This is strong stability, but the fitted coefficients do not lie exactly on the ideal line: at $u=.1$, means with 1,000 observations are .1878/.1838 for the single-signal/XOR tasks, compared with the ideal .2.

A separate set of 120 ideal-condition checks covers four intrinsic error rates and gives maximum coefficient error $4.77\times10^{-7}$. The ideal checks validate the derivation and solver. The independent-sample experiment tests stability of the learned result on the common probability scale. These remain distinct forms of evidence.

The resulting explanation has explicit conditions: **state selection controls representation freedom; confidence shrinkage matches the attenuation of the decision signal by noise.** Known rules and symmetric channels make this interpretation possible. Identifying the channel in an unknown real workflow is not implemented in this study.

Evidence PAWM-U01–U06: [mechanism protocol](../mechanism_protocol.json), [operator derivation](../tradeoff_mechanism.md), [stability at equal effective reversal probabilities](../mechanism_study/invariance.csv), [measured departures](../mechanism_study/summary.csv), [ideal checks](../mechanism_study/ideal_checks.csv). The main trade-off and independent mechanism results are fixed at `a439c80`.

## The research outcome so far

The sequence connects three ideas: state complexity becomes a trade-off between information loss and estimation error; an exact risk decomposition identifies benefits and failures of candidate screening within the same state algorithm; and the new probability-shrinkage layer connects convex trade-offs to attenuation by a noise channel.

The original state algorithm, the unsuccessful Top-2 extension, the two-stage confidence method, and every stage's protocol and results together constitute the research record. Each current advantage has a defined comparison: lower sample requirements than an all-feature representation, less validation computation than full-bank validation, and better probability quality under specified input noise. The cost in clean probability quality, finite-validation error, state-omission example, and channel assumptions explain when those advantages hold and identify the next questions.
