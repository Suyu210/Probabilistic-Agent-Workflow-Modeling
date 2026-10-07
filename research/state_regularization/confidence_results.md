# PAWM: regularizing state and confidence

**The combined method makes a clear advance: a single shrinkage coefficient improves probability prediction when important inputs are corrupted, while preserving a compact state representation.** The two components have complementary roles. State regularization determines which information to retain; confidence regularization determines how strongly to trust it.

Under the prespecified equal mixture of normal and corrupted environments, mean risk decreases in 10 of 12 settings relative to the original state selector, is unchanged in 1, and increases by only 0.000018 in 1. Paired intervals exclude zero for 8 improvements. Against a full-feature model given exactly the same shrinkage procedure, the combined method is better in **12/12 settings**, with all 12 intervals supporting that direction.

## 1. One additional variable

The original algorithm first selects a state representation and fits probabilities $q$. The confidence layer then uses

```math
q_\lambda(a\mid s)=(1-\lambda)q(a\mid s)+\lambda/K,
\qquad 0\leq\lambda\leq1.
```

Each model gains one shared coefficient $\lambda$. Its state representation and original counts remain fixed.

Validation selects the coefficient using an equally weighted mixture of normal inputs and prespecified corrupted inputs. The corruption independently flips each of the two potential signal bits with probability 20%, retaining the recorded action label. Enumerating the four flip combinations gives the exact empirical expectation. State selection and confidence selection sequentially reuse the same 100 validation records; no extra validation data are added. Controls include the original method, shrinkage fitted only to normal validation data, full features with shrinkage, and full-bank direct validation followed by shrinkage.

The protocol was committed as `12f29cf` before execution. The design contains two mechanisms, training sizes 100 and 1,000, additional training-label error rates 0%, 10%, and 20%, and deployment-input error rates 0%, 10%, and 20%. Each setting uses 30 fresh seeds (400–429): 360 fitted conditions, 7,560 deployment evaluations, and 2,520 mixture evaluations. Every representation and coefficient is frozen before population-risk evaluation. Intervals below are pointwise paired-bootstrap 95% intervals.

## 2. Robustness gains and the cost under normal inputs

First consider the four settings without additional training-label errors. Risk is NLL with natural logarithms; lower is better.

| Scenario | Training size | Original mixture risk | Combined mixture risk | Mixture excess-risk reduction | Normal-input risk increase | Risk reduction at 20% input corruption |
|---|---:|---:|---:|---:|---:|---:|
| Single signal | 100 | 0.511245 | **0.476307** | **87.67%** | 0.016468 | **0.086343** |
| Single signal | 1,000 | 0.502854 | **0.474402** | **90.44%** | 0.022662 | **0.079565** |
| XOR | 100 | 0.593979 | **0.542128** | **90.76%** | 0.043283 | **0.146985** |
| XOR | 1,000 | 0.605474 | **0.538828** | **97.12%** | 0.049670 | **0.182964** |

Mixture excess risk subtracts the optimum available to one predictor when environment identity is unobserved: $h(0.18)$ for single signal and $h(0.228)$ for XOR. For XOR with 1,000 training samples, excess risk falls from 0.068626 to 0.001979. At 20% input corruption, risk falls from 0.881495 to 0.698531, a **20.76%** reduction.

Across these four settings, the absolute gain in the corrupted environment is approximately **3.4–5.2 times** the cost in the normal environment, substantially improving the equal-weight mixture. The gain comes primarily from controlling overconfidence. Under normal inputs, NLL increases relative to the original method in 11 of the 12 settings and is unchanged in 1.

![Paired changes in normal-input risk and input robustness](confidence_study/figures/confidence_tradeoff.png)

Across all 12 mixture settings:

| Combined method compared with | Better / equal / worse | Favorable intervals excluding zero | Adverse intervals excluding zero |
|---|---:|---:|---:|
| Original state regularization | **10/1/1** | 8 | 0 |
| State regularization + normal-data calibration | **10/1/1** | 8 | 0 |
| Full features + identical robust calibration | **12/0/0** | 12 | 0 |
| Direct validation selection + identical robust calibration | **10/0/2** | 5 | 1 |

The comparisons clarify why both layers matter. Shrinking a full-feature model does not remove unnecessary state distinctions; selecting states alone does not sufficiently control confidence after input corruption. The combination addresses both data use and probability calibration.

The clearest adverse setting against direct validation followed by calibration is XOR with 100 training samples and 20% additional label error. The mixture-risk difference is +0.006457, with an interval of approximately [0.000030, 0.014659]. At seed 402, the state selector chooses the empty projection and loses the necessary interaction. Probability shrinkage cannot restore that information. The combined method retains every necessary feature in 359 of its 360 fits.

## 3. Mathematical mechanism: second-order clean cost, first-order corrupted-input benefit

Let $p_j$ be the cached probability assigned to the correct action, $w_j$ its weight, and $u=1/K$. The scalar objective satisfies

```math
L(\lambda)=-\sum_jw_j\log\bigl(p_j+\lambda(u-p_j)\bigr),
\qquad
L''(\lambda)=\sum_jw_j\frac{(u-p_j)^2}{\bigl(p_j+\lambda(u-p_j)\bigr)^2}\geq0.
```

The problem is convex. Endpoint derivatives are checked first; when the optimum is interior, bisection finds its unique derivative root without refitting the base model.

An ideal binary model makes the tradeoff explicit. If the correct action has probability 0.9 under normal inputs, a small amount of shrinkage incurs clean risk

```math
R_0(q_\lambda)-R_0(q)=\frac89\lambda^2+O(\lambda^3).
```

If input noise flips the decision rule with probability $\delta$, the corrupted-input risk has slope

```math
\left.\frac{\mathrm d}{\mathrm d\lambda}R_\rho(q_\lambda)\right|_{\lambda=0}
=-\frac{32}{9}\delta.
```

**The clean cost begins at second order; the corrupted-input benefit begins at first order.** Moderate shrinkage can therefore exchange a relatively small clean-risk cost for a larger robustness gain.

For mixture weight $\beta$, the ideal optimum is $\lambda^*=2\beta\delta$. Here $\beta=0.5$ and the reference input-error rate is 20%, giving $\lambda^*=0.2$ for single signal and $\lambda^*=0.32$ for XOR. When training size increases from 100 to 1,000, mean observed coefficients rise from 0.1752 to 0.1872 and from 0.2633 to 0.2978, respectively, consistent with this mechanism.

When training records already contain substantial noise, estimated probabilities are less extreme and need less additional shrinkage. Across the main method's 360 fits, 217 select an interior coefficient and 143 select zero. The method does not impose the same shrinkage on every model. All coefficients are less than 1, preserving the action-probability ranking of the same base model. The improvements concern probability quality and NLL; the ordering of next-action predictions is unchanged.

## 4. Generalization, stability, and computation

**Generalization and robustness.** Relative to the original state selector, the combined method has lower mean risk in 21 of 24 nonzero-deployment-corruption settings, ties in 2, and is slightly worse in 1. At the reference 20% corruption level, there are 11 improvements and 1 tie. Against full features with identical shrinkage, all 12 normal-input settings improve; corrupted-input settings contain 19 improvements and 5 adverse differences.

**Small-sample performance.** With no extra training-label errors, 100 training samples bring mixture excess risk to 0.004914 and 0.005280 for the two tasks. These values concern the new mixture objective, which includes both normal and corrupted inputs.

**Stability.** In the four settings without extra training-label errors, across-seed standard deviation of mixture risk falls by approximately **69.8%–91.9%**. For XOR with 1,000 training samples, it falls from 0.016557 to 0.001345.

![Four approaches in the mixture environment](confidence_study/figures/confidence_mixture.png)

**Convergence.** Bisection halves the search interval at each step. After 20 steps its width is $2^{-20}\lt10^{-6}$, with coefficient error at most half that width. Every interior solution in this study takes 20 bisections; endpoint solutions follow directly from derivative signs. The added optimization stage therefore has a clear global solution structure and precision guarantee.

**Runtime.** The following are median total times from seven separate local measurements, with validation size 100 and 5 features.

| Method | Training size 100 | Training size 1,000 |
|---|---:|---:|
| Original state regularization | 5.36 ms | 46.89 ms |
| State regularization + normal-data calibration | 6.57 ms | 48.72 ms |
| **State regularization + robust calibration** | **10.67 ms** | **51.33 ms** |
| Direct validation selection + robust calibration | 19.49 ms | 59.85 ms |
| Single full-feature model + robust calibration | 3.80 ms | 5.79 ms |

At training size 1,000, the added cache construction and scalar optimization together have a median time of **4.49 ms**; scalar optimization alone has a median of approximately 1.51 ms. Total time increases by **9.46%** relative to the original method and is **14.24%** lower than direct validation followed by calibration. The fixed calibration overhead occupies a larger share at smaller training sizes. A combined-model prediction takes approximately 2.66 microseconds, compared with 2.08 for the original model.

**Complexity and storage.** Let $m$ be validation size, $\varepsilon$ coefficient tolerance, $s$ the final feature count, and $K$ the action count. Building the four-mask cache costs $O(m(s+K))$; scalar optimization costs $O(m\log(1/\varepsilon))$. The cache uses $O(m)$ space, and deployment stores only one additional coefficient. Prediction remains $O(s+K)$. The original candidate-training cost, $O(n(d+1)2^d)$, is unchanged.

## 5. Research conclusion

The study yields a compact two-layer method: **state regularization constrains representation freedom; confidence regularization constrains probability extremity.** One addresses information retention, the other how strongly to trust information under noise. Both choices use the same validation budget, with a small added computational stage.

The two-layer method was retained as the main approach for input uncertainty, with the original state selector retained as the control when normal-input performance takes priority. The next mathematical question concerned the mixture weight $\beta$: how should a working point reflect the application's preference between clean accuracy and input robustness? The single case of a missed state feature was retained as a concrete example for analyzing state-selection error.

Research records:

- [Frozen protocol](confidence_protocol.json) and [full mathematical derivation](confidence_theory.md).
- [Condition-level probability risks](confidence_study/metrics.csv), [mixture summaries](confidence_study/mixture_summary.csv), [paired mixture comparisons](confidence_study/mixture_comparison.csv), and [paired comparisons by corruption level](confidence_study/comparison.csv).
- [Raw timings](confidence_runtime/runtime_raw.csv), [timing summaries](confidence_runtime/runtime_summary.csv), and the protocol copies and source fingerprints in each directory.
- All 194 tests passed. The 7,560 risk records, 2,520 mixture records, and 70 timing runs were checked. Figures are available in PNG and PDF.

At this stage, all changes were saved locally on the research branch. The original baseline and earlier experimental results were unchanged.
