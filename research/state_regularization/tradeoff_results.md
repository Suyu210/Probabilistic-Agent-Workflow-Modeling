# PAWM: probability mechanisms and stability of the tradeoff path

**Confidence regularization can be understood as matching the attenuation of a decision signal by a noise channel.** A symmetric binary channel gives the predetermined relation $\lambda^*=2u$. In an independent experiment, shrinkage paths nearly coincide when reference noise strength changes while the effective rule-flip probability $u$ stays fixed. This common probability scale explains the algorithm more directly than ranking individual weights.

## 1. Two distinct control quantities

With the state representation and fitted probabilities fixed, the confidence layer is

```math
q_\lambda(a\mid s)=(1-\lambda)q(a\mid s)+\lambda/K.
```

The coefficient $\lambda$ controls shrinkage toward the uniform distribution. A second coefficient, $\beta$, weights normal and corrupted validation losses:

```math
\lambda_\beta\in\arg\min_{0\leq\lambda\leq1}
\{(1-\beta)C(\lambda)+\beta P(\lambda)\}.
```

The weight $\beta$ expresses the objective's preference. When the objective represents a mixture of normal and corrupted environments, it can also represent the assumed fraction of the corrupted environment at design time. The actual fraction is denoted separately by $\gamma$; the two vary independently during evaluation.

A more direct probability quantity is $u=\beta\delta$, where $\delta$ is the probability that reference input noise flips the decision rule. For a single signal, $\delta=\rho$; for two-bit XOR, $\delta=2\rho(1-\rho)$. The same per-bit error rate does not disrupt every decision rule equally.

## 2. Three mathematical statements with different scopes

**General tradeoff structure.** For any fixed model with positive probabilities, any action count, and a fixed corruption distribution, both NLL objectives are convex in $\lambda$. As $\beta$ increases, an exact optimum's normal validation loss cannot decrease, and its corrupted validation loss cannot increase. A moving interior path satisfies

```math
\frac{dP}{dC}=-\frac{1-\beta}{\beta}.
```

For example, $\beta=0.25$ corresponds locally to exchanging one unit of additional normal loss for three units of reduced corrupted loss. This marginal interpretation follows from the objective, without fitting an experimental curve.

**Signal attenuation under symmetric noise.** In binary classification, uniform shrinkage multiplies the difference between the two class probabilities by $1-\lambda$. A symmetric channel with effective rule-flip probability $u$ multiplies the same difference by $1-2u$. If the base model matches the normal conditional probabilities, matching the two gives

```math
\boxed{\lambda^*=2u=2\beta\delta.}
```

This relation is independent of intrinsic clean error $e$, provided $e\lt 1/2$. Its slope is predetermined, not adjusted to the observed results. Under the project's uniform-input mechanisms, fixing the decision rule and $u$ fixes the population joint distribution. Any fixed predictor therefore has the same population mixture risk under these equivalent channels. Differences in coefficients fitted to finite validation samples must be measured separately.

**Cost of environment mismatch.** For the ideal model, let $e_\beta=e+(1-2e)\beta\delta$. When the design weight is $\beta$ and the actual environment fraction is $\gamma$, excess risk is exactly

```math
R_\gamma(\beta)-h(e_\gamma)
=D_{\mathrm{KL}}\!\left(\mathrm{Bern}(e_\gamma)
\,\|\,\mathrm{Bern}(e_\beta)\right).
```

Near the matching point, the cost is $O((\beta-\gamma)^2)$. This supplies a continuous, interpretable cost of choosing the wrong working point, without requiring one constant weight to be best everywhere. General convex tradeoff ordering and the exact symmetric-channel relation have different scopes. Asymmetric or state-dependent channels require their biases and different attenuation directions to be retained; they cannot all reduce to $\lambda=2u$. See the [mechanism derivation](tradeoff_mechanism.md) and [full tradeoff analysis](tradeoff_theory.md).

## 3. Independent test: equal disruption, equal shrinkage?

The mechanism protocol was fixed in `ef95474` before numerical outcomes of the main study were inspected. It uses fresh seeds 600–629, two tasks, training sizes 100 and 1,000, and 100 validation records. Reference input-error rates are 10%, 20%, and 30%, with effective rule-flip probabilities fixed at $u=0,0.025,0.05,0.075,0.1$. Weights are calculated in advance from $\beta=u/\delta$; no fitted slope, intercept, or outcome-dependent horizontal rescaling is used. The design contains 120 base fits, 1,800 predictors, and 600 within-model, same-$u$ cross-channel comparison groups.

**Cross-channel stability is strong.** For each of the four positive $u$ levels, three reference channels are compared within each model:

| Task | Training size | Mean cross-channel coefficient range | Maximum range | Mean NLL range under the same mixture distribution |
|---|---:|---:|---:|---:|
| Single signal | 100 | 0.000111 | 0.004834 | 0.00000373 |
| Single signal | 1,000 | 0.000351 | 0.003842 | 0.00001760 |
| XOR | 100 | 0.000259 | 0.001940 | 0.00001560 |
| XOR | 1,000 | 0.000154 | 0.000984 | 0.00000950 |

Each row averages over 30 seeds and four positive exposure levels, totaling 120 groups. At zero exposure, all three channels give exactly the same solution. Every one of the 120 base representations retains the necessary features.

**Stability and absolute accuracy are distinct.** At training size 1,000, averaging over three reference channels and 30 seeds gives:

| Effective rule-flip probability $u$ | Ideal $2u$ | Observed single-signal $\lambda$ | Observed XOR $\lambda$ |
|---:|---:|---:|---:|
| 0 | 0 | 0.0260 | 0.0240 |
| 0.025 | 0.05 | 0.0521 | 0.0488 |
| 0.05 | 0.10 | 0.0894 | 0.0870 |
| 0.075 | 0.15 | 0.1372 | 0.1337 |
| 0.10 | 0.20 | 0.1878 | 0.1838 |

Finite-sample paths are stable on the common probability scale, but their coefficients do not all equal the ideal values. Mean shrinkage at zero exposure is still approximately 0.024–0.026. Both base-probability estimation and the fixed 100-record validation sample contribute to the observed deviations. At $u=0.1$, increasing training size from 100 to 1,000 moves the single-signal mean from 0.1516 to 0.1878 and the XOR mean from 0.1478 to 0.1838, toward the ideal value 0.2. This absolute deviation and cross-channel stability are separate measures.

![Predetermined probability scale and cross-channel agreement](mechanism_study/figures/channel_invariance.png)

A separate check covers 120 ideal analytic conditions with intrinsic errors $e=0.05,0.1,0.2,0.3$. The solver's maximum coefficient error relative to $2u$ is $4.77\times10^{-7}$, and the maximum objective difference from theoretical entropy is $4.85\times10^{-13}$. These checks validate the derivation and implementation; the fresh-sample experiment above evaluates learned models. Tests also check population-risk equality for arbitrary fixed fitted predictors under equivalent channels, and shrinkage-operator identities for symmetric three-class and five-class channels.

## 4. Fixed-weight paths: shape and population performance

The main protocol was fixed in `ae25731`: six weights $\beta=0,0.1,0.25,0.5,0.75,1$, two tasks, training sizes 100 and 1,000, additional training-label error rates 0% and 20%, 100 validation records, and 30 fresh seeds (500–529). Reference input error is fixed at 20%; deployment also tests 0%, 10%, 20%, and 30%. There are 240 base fits, 1,920 predictor records, and 9,600 mixture-risk records. All paths and budget selections are fixed before population-risk calculation.

The following are across-seed means at training size 1,000 with no extra training-label errors. Risk is natural-log NLL; lower is better.

| $\beta$ | Single-signal $\lambda$ | Single-signal normal risk | Single-signal corrupted risk | XOR $\lambda$ | XOR normal risk | XOR corrupted risk |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.0331 | 0.3308 | 0.6615 | 0.0265 | 0.3329 | 0.8556 |
| 0.1 | 0.0527 | 0.3324 | 0.6515 | 0.0638 | 0.3359 | 0.8231 |
| 0.25 | 0.0990 | 0.3372 | 0.6297 | 0.1511 | 0.3478 | 0.7625 |
| 0.5 | 0.1961 | 0.3530 | 0.5972 | 0.3111 | 0.3847 | 0.6946 |
| 0.75 | 0.2963 | 0.3770 | 0.5802 | 0.4727 | 0.4368 | 0.6616 |
| 1 | 0.3967 | 0.4071 | 0.5747 | 0.6345 | 0.5013 | 0.6517 |

The corrupted-risk columns use 20% input error. Optimal empirical calibration on normal inputs may itself require positive shrinkage, so $\beta=0$ is not the unshrunk original model.

![Confidence paths and probability-risk tradeoffs](tradeoff_study/figures/confidence_path.png)

All 240 empirical paths satisfy the normal/corrupted-loss monotonicity checks. No shrinkage path reverses direction: 212 increase and 28 remain constant. Every base representation retains the necessary features. At the population level, 17 paths contain a local decrease in normal risk and 28 contain a local increase in corrupted risk, covering 20 and 32 adjacent edges, respectively. These observations record finite-validation error; the empirical-objective theorem is not a strict monotonicity guarantee for every population-risk curve.

![Comparing design weights in a fixed actual environment](tradeoff_study/figures/environment_mismatch.png)

Each row in the figure fixes the same actual environment fraction $\gamma$. The low-risk region moves with $\gamma$, showing why confidence should respond to the environment rather than favoring one fixed weight. The stress test at 30% input error exceeds the calibration reference strength. For XOR with 1,000 samples, risk at $\beta=0,0.5,1$ falls from 1.0190 to 0.7915 and 0.6987, consistent with stronger input disruption requiring stronger shrinkage.

Without extra training-label errors, $\beta=\gamma$ has the lowest mean risk among the six candidates in all 20 actual-mixture settings. Including the 20% label-error conditions, the count is 34/40. All six exceptions occur with label errors; the largest mean gap is 0.000322. This describes prespecified candidates without using population results to choose deployment weights. Label errors also produce an interpretable plateau: with 20% additional label noise, all 120 models choose zero shrinkage at $\beta=0$ and 0.1, reflecting an already less extreme base estimate.

## 5. An example of selecting a working point

The prespecified rule allows normal validation NLL to increase by at most 0.01 relative to calibration at $\beta=0$, then selects the largest feasible $\beta$ from the six-point grid. The empirical path ordering makes this a point with the lowest corrupted validation loss among affordable path points.

All 240 selections satisfy the validation budget. Their population clean-risk increments also stay within 0.01 in 211 cases (87.9%); the largest population increment is 0.0321. Thus 0.01 is a user-specified validation budget, not a population-risk upper bound or evidence of algorithmic superiority.

In the ideal model, the same 0.01 budget gives a continuous weight ceiling of 0.298 for single signal and 0.186 for XOR. On the fixed grid, the selected weights are 0.25 and 0.1. The difference follows from how strongly the noise acts on each decision rule, without fitting a separate empirical curve to each task.

## 6. Solving the path and its computational cost

Each weight still defines a one-dimensional convex problem. Interior solutions need at most 20 bisections to reduce the coefficient interval below $10^{-6}$. The six working points share the fitted model and probability cache; only the weights change afterward. With 100 validation records, the shared cache requires 400 probability predictions, compared with 2,100 when rebuilding it for each weight, an 80.95% reduction. The six scalar optimizations are still solved separately.

| Median local total time | Training size 100 | Training size 1,000 |
|---|---:|---:|
| Original state model | 5.78 ms | 43.46 ms |
| One weight | 9.56 ms | 45.52 ms |
| Shared six-weight path | 15.67 ms | 52.84 ms |
| Rebuilt cache for each of six weights | 24.52 ms | 62.45 ms |

Each setting uses one warm-up and seven measured repetitions, with randomized order and independent execution in one process. At 1,000 samples, the shared path's combined calibration stage has a median time of 10.58 ms, compared with 18.47 ms for separate cache construction. The shared implementation also returns both normal and corrupted diagnostic losses, while the earlier independent solver returns only mixture loss. The comparison concerns the cost of producing the same six predictors.

Sharing reduces calibration time by 42.70% and total time including base fitting by 15.39%. Both implementations produce exactly the same six coefficients. The efficiency gain comes from reusing probability calculations, without changing the statistical objective.

For $B$ weights, validation size $m$, final feature count $s$, and action count $K$, shared cache construction costs $O(m(s+K))$, and solving costs $O(Bm\log(1/\varepsilon))$. After choosing a working point, deployment needs only one shrinkage coefficient and prediction remains $O(s+K)$. The original state-candidate search complexity is unchanged.

## 7. Supporting records

- [Main protocol](tradeoff_protocol.json), [raw predictor results](tradeoff_study/metrics.csv), [mixture risks](tradeoff_study/mixture_metrics.csv), and [path diagnostics](tradeoff_study/path_diagnostics.csv).
- [Paired comparisons by deployment environment](tradeoff_study/comparison.csv) and [by mixture environment](tradeoff_study/mixture_comparison.csv), with pointwise bootstrap 95% intervals from 30 paired seeds.
- [Independent timings](tradeoff_runtime/runtime_raw.csv) and [summaries](tradeoff_runtime/runtime_summary.csv).
- [Mechanism protocol](mechanism_protocol.json), [all mechanism records](mechanism_study/metrics.csv), [cross-channel ranges](mechanism_study/invariance.csv), and [ideal-condition checks](mechanism_study/ideal_checks.csv).

All 248 tests passed. Both study matrices, 56 formal timing runs, and three figures were completed; all result directories retain protocol copies and source fingerprints. The mathematical direction is now clear: **control representation complexity through state selection, and explain confidence regularization through the attenuation of a decision signal by a noise channel.**

The original v1.0.0 baseline and all earlier experimental results were preserved. This stage saved research results locally only.
