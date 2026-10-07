# PAWM state regularization: strengths, mechanism, and next step

**This algorithmic direction has a clear use: concentrate limited data on informative states, improve sample efficiency, reduce the effect of training noise, and reduce validation-selection work.** Compared with retaining every feature, small-sample predictions are more accurate, less variable, and more compact. Compared with validating every candidate directly, penalty-based filtering further narrows the selection problem and its computation.

This report evaluates the original regularized state selector. Top-2 was a local extension that did not outperform it; that result is separate from the strengths of the underlying state-selection method.

The study uses five binary features, single-signal and XOR mechanisms, and 10% intrinsic action noise. Training sizes are 100 and 1,000, with 100 independent validation records. Additional training-label error and prediction-time signal-input error each take values 0%, 10%, and 20%. Each setting uses 30 fresh seeds: 360 fitted conditions, 1,080 evaluation conditions, and 5,400 model-result rows. Population risk is evaluated only after model selection; validation records receive no additional corruption. Results concern the controlled mathematical experiment, and intervals are pointwise paired-bootstrap 95% intervals. Sample-efficiency and timing findings come from the completed preceding study.

## 1. Main findings

| Dimension | Result | Algorithmic value |
|---|---|---|
| Predictive generalization | With 100 training samples and no added corruption, excess NLL falls by **89.7% and 84.2%** relative to the full-feature model | Less estimation error from nuisance refinement |
| Sample efficiency | The fixed excess-NLL target needs 300 and 1,000 samples, versus 3,000 for the full-feature model in both scenarios | Sample requirements on the tested grid fall to **1/10 and 1/3** |
| Training-noise robustness | With normal inputs, all 12 settings outperform the full-feature model; all 8 settings with added label errors also have smaller risk increments | Retains useful relationships despite errors in training records |
| Small-sample stability | With no added corruption and 100 samples, risk standard deviation falls by **61.9% and 48.1%** | Results are more concentrated across samples |
| Compact representation | In the same conditions, mean parameter count falls from 32 to **2.27 and 4.27**; all 360 selections retain the necessary features | Removes nuisance states while preserving interaction information |
| Selection time | With five features and 1,000 training and validation records each, median total time falls from approximately 136 ms for direct validation to **56 ms** | Approximately **58.7%** lower local runtime |
| Computational complexity | Validation evaluates $L$ candidates instead of all $2^d$ models; training still traverses every projection | Savings occur in validation; training counts remain an optimization opportunity |

“Convergence” here concerns how much data is needed to reach a prediction-error target. Count models have no iterative optimization stage. Sample efficiency and program runtime are evaluated separately.

## 2. Why the advantages occur together

The full-feature model spreads observations over 32 states. The single-signal task needs only 2 states, and XOR needs only 4. Retaining sufficient features while merging nuisance distinctions increases the average number of observations per relevant state by factors of **16 and 8**, respectively. This explains why the same representation change can improve probability estimation and reduce the influence of random errors.

For a fixed state with $N$ observations and action probability $p$, add-one smoothing gives

```math
\widehat p=\frac{N_1+1}{N+2},\qquad
\mathbb E[\widehat p]-p=\frac{1-2p}{N+2},\qquad
\mathrm{Var}(\widehat p)=\frac{Np(1-p)}{(N+2)^2}.
```

The research problem is to choose which distinctions to merge: remove nuisance refinement while preserving necessary interactions. Regularized selection retained every necessary feature in all 360 fits of this study.

At 100 training samples with no additional corruption, the detailed results are below. Lower NLL is better; excess risk subtracts the optimum $h(0.1)=0.325083$.

| Scenario | Method | Mean NLL | Excess NLL | Across-seed standard deviation | Mean parameter count |
|---|---|---:|---:|---:|---:|
| Single signal | Full features | 0.44463 | 0.11955 | 0.02477 | 32.00 |
| Single signal | Regularized selection | **0.33739** | **0.01231** | **0.00943** | **2.27** |
| XOR | Full features | 0.44244 | 0.11736 | 0.02039 | 32.00 |
| XOR | Regularized selection | **0.34366** | **0.01857** | **0.01058** | **4.27** |

The standard-deviation advantage is concentrated in the small-sample setting. With 1,000 training samples, regularization has lower mean error but not lower standard deviation. Mean accuracy and variability therefore remain separate objectives.

## 3. Robustness to training-label errors

With 20% additional training-label errors and uncorrupted prediction inputs:

| Scenario | Training size | Full-feature NLL | Regularized NLL | Full-feature risk increment | Regularized risk increment |
|---|---:|---:|---:|---:|---:|
| Single signal | 100 | 0.54318 | **0.41608** | 0.09855 | **0.07869** |
| XOR | 100 | 0.54915 | **0.42845** | 0.10671 | **0.08480** |
| Single signal | 1,000 | 0.42554 | **0.40884** | 0.08747 | **0.07918** |
| XOR | 1,000 | 0.43243 | **0.41508** | 0.09269 | **0.08471** |

Each increment is paired with the same method on the same underlying data without the additional label errors. Combining the 10% and 20% error levels, all 8 settings have smaller increments, with paired-difference intervals supporting that direction. The selector achieves both lower final risk and less degradation from training noise.

Including errors in important prediction inputs, regularized mean risk is lower in **28 of the 36 settings against full features** and **25 against direct validation selection**. The figure includes every setting; blue favors regularization.

![All noise conditions relative to the full-feature model](robustness_study/figures/regularized_minus_fine.png)

With normal inputs, regularization has lower mean risk than direct validation in 11/12 settings. Across the full matrix, pointwise intervals support 28 improvements and 7 adverse differences against full features; against direct validation, the counts are 7 and 6. The benefit of selecting a representation is clearest; the extra benefit of penalty-based filtering depends more on the condition.

![All noise conditions relative to direct validation selection](robustness_study/figures/regularized_minus_validation_only.png)

Misread signal inputs expose a specific weakness. With uncorrupted training records, 100 samples, and 20% input error under XOR, regularized risk is 0.86059, compared with 0.70896 for full features. Regularization learns the clean task more accurately and predicts more confidently. When the input signal weakens, that confidence also needs adjustment. Its risk increment from input corruption exceeds the full-feature model's in every nonzero-input-corruption setting.

The phenomenon has an exact explanation. If $a_f$ is the probability assigned to the action indicated by the observed rule, and $p_\rho$ is the effective error rate after input corruption, a fixed model satisfies

```math
R_\rho(f)-R_0(f)
=(p_\rho-0.1)\,
\mathbb E\!\left[\log\frac{a_f}{1-a_f}\right].
```

State selection and confidence control are therefore connected research questions. For a single signal, $p_\rho=0.1+0.8\rho$; for XOR, $p_\rho=0.1+1.6\rho(1-\rho)$. The risk floor becomes $h(p_\rho)$, which is the floor used for excess risk in this study.

## 4. Generalization, convergence, and computation

**Generalization.** In the preceding study, regularized models retained low risk when nuisance-feature frequencies changed. This study adds evidence of resilience to random errors in training labels. Together they support more efficient use of informative data by removing unnecessary state distinctions.

**Statistical convergence.** The preceding target was mean excess NLL at most 0.01, sustained at every larger tested sample size. Regularization reached it at 300 samples for single signal and 1,000 for XOR, compared with 3,000 in both cases for full features. The fixed-representation estimation bound depends on state count, so removing unnecessary states primarily improves the coefficient governing sample demand. Direct validation reaches the same thresholds, showing a shared benefit of appropriate representation selection.

**Runtime.** All three selectors train the complete bank; filtering saves validation work. With five features and 1,000 training and validation records each, the original method validates only 3 candidates, compared with 32 for direct validation. Across seven repetitions, median total times are 56.17 ms and 135.99 ms. Training one fixed full-feature model takes approximately 2.20 ms, with the statistical performance reported above. The established benefits are lower sample demand and less candidate-validation work, not universally faster training.

**Complexity and deployment.** Let $n$ be training size, $m$ validation size, $d$ the number of binary features, $K$ the action count, $L$ the candidate count, and $s$ the final feature count.

| Stage | Current complexity | Research focus |
|---|---|---|
| Full-bank training | $O(n(d+1)2^d)$ for fixed $K$ | Reuse sufficient counts to reduce repeated scans |
| Full-bank validation | $O(m(d+K)2^d)$ | Narrow the bank using training-side filtering |
| Shortlist validation | At most $O(mL(d+K))$ | Observed candidate count falls from 32 to 2–6 |
| Final-model prediction | $O(s+K)$ | Predict with fewer state features |
| Bank state entries | At most $\min(n2^d,3^d)$ | Training storage still grows with dimension; deployment retains only the final model |

Memory bytes have not been measured; parameter counts and state entries are structural measures. Detailed timings, learning curves, and all preceding results are in the [candidate-expansion and efficiency report](expansion_results.md).

## 5. Next step: confidence after state selection

The main algorithm can be characterized as **state regularization for small, noisy decision datasets: learn a sufficient, compact representation to improve prediction, sample efficiency, and selection cost.**

The next small algorithm study was to examine confidence regularization after state selection, beginning with a simple probability shrinkage rule:

```math
q_\lambda(a\mid s)=(1-\lambda)\widehat q(a\mid s)+\frac{\lambda}{K},
\qquad 0\leq\lambda\leq1.
```

State regularization determines which information to retain; confidence regularization determines how strongly to trust it. The proposed sequence was to derive the binary-model tradeoff between accuracy and input noise, then test it in a fresh fixed experiment, adding one component at a time. At this stage, probability shrinkage was a research question rather than an established benefit. Analysis of structural recovery continued to serve the same goal: preserve sufficient information and constrain unnecessary freedom.

Research records:

- [Frozen protocol](robustness_protocol.json), committed locally as `ce32482` before execution, and [mathematical derivation](robustness_theory.md).
- [Individual results](robustness_study/metrics.csv), [means, standard deviations, and quantiles](robustness_study/summary.csv), [paired differences and intervals](robustness_study/comparison.csv), and [source fingerprints](robustness_study/metadata.json).
- All 157 tests passed. Checks covered the protocol, source fingerprints, paired baselines, frozen model choices, risk floors, and all summaries. Both figures are available as PNG and PDF.

At this stage, all work remained on the local research branch. The original baseline and preceding experiments were unchanged.
