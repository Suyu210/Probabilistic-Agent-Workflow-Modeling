# How state regularization improves statistical efficiency

Reading edition of the [frozen v1.1.0 source](https://github.com/Suyu210/Probabilistic-Agent-Workflow-Modeling/blob/v1.1.0/research/state_regularization/robustness_theory.md). Only mathematical rendering syntax and relative links have been adapted.

State regularization has a concrete mechanism: when several detailed contexts share the same action distribution, pooling them gives each estimated probability more observations. This can improve prediction with limited or noisy data, simplify the chosen model, and reduce validation work. The primary comparison is the original regularized selector against the all-feature model and direct validation; top two remains an ablation.

The analysis below connects that mechanism to three useful quantities: observations per state, the Bayes risk after a noise channel, and an exact relation between confidence and noise degradation.

## 1. Pooling states concentrates the available evidence

With $d$ independent binary features, an all-feature state receives $n/2^d$ observations on average. A representation retaining $s$ sufficient features receives $n/2^s$, multiplying the available observations per state by $2^{d-s}$. In this experiment, removing three nuisance bits gives the XOR model eight times as many observations per relevant state; retaining the one sufficient signal gives the single-signal model sixteen times as many.

For a state with $N$ observations and true action-one probability $p$, the add-one estimate is $\widehat p=(N_1+1)/(N+2)$. Conditional on $N$,

```math
\mathbb E[\widehat p]-p=\frac{1-2p}{N+2},\qquad
\mathrm{Var}(\widehat p)=\frac{Np(1-p)}{(N+2)^2}.
```

These formulas explain the benefit of avoiding unnecessary subdivisions: larger relevant-state samples reduce the smoothing bias and, as sample sizes grow, the estimation variance. Keeping the essential interaction preserves the action rule while pooling nuisance distinctions. Direct validation can obtain the same pooling benefit; the penalty adds a training-based screen before the limited validation sample makes its final choice.

## 2. Two noise channels with explicit solutions

Let $X_1,X_2,Z_1,Z_2,Z_3$ be independent fair bits. The deterministic rule is $g(X)=X_1$ for the single-signal scenario and $g(X)=X_1\oplus X_2$ for interaction. The original action is

```math
Y=g(X)\oplus E,\qquad E\sim\mathrm{Bernoulli}(e),\qquad e=0.1.
```

The evaluation target is $Y$, including its base outcome noise.

**Training-label corruption** changes only recorded training actions:

```math
\widetilde Y=Y\oplus B,\qquad B\sim\mathrm{Bernoulli}(\eta).
```

The independent base and recording flips cancel when both occur. Therefore the effective training-label error relative to $g$ is

```math
e_\eta=\Pr(E\oplus B=1)
=e(1-\eta)+(1-e)\eta=0.1+0.8\eta.
```

At $\eta=0,0.1,0.2$, these error rates are $0.1,0.18,0.26$. The independent validation set retains base outcome noise only.

**Deployment-signal corruption** changes the two potential signal inputs, after a model is fitted and selected:

```math
W_j=X_j\oplus C_j,\qquad
C_1,C_2\overset{\mathrm{iid}}\sim\mathrm{Bernoulli}(\rho).
```

The nuisance bits and target $Y$ stay unchanged. Each selected model is frozen across all three values of $\rho$.

For a uniform bit passed through this symmetric channel, $W_j$ remains uniform and is independent of $C_j$:

```math
\Pr(C_j=c\mid W_j=w)=\Pr(C_j=c),\qquad
X_j=W_j\oplus C_j.
```

For the single-signal rule, conditioning on the observed inputs gives

```math
Y=W_1\oplus C_1\oplus E,\qquad
p_\rho^{\mathrm{single}}=\Pr(Y\ne W_1\mid W)
=0.1+0.8\rho.
```

Corrupting $W_2$ does not affect this Bayes rule because the second potential signal was irrelevant in this scenario. For interaction,

```math
Y=W_1\oplus W_2\oplus C_1\oplus C_2\oplus E.
```

Exactly one channel flip changes the parity, so

```math
\Pr(C_1\oplus C_2=1)=2\rho(1-\rho),\qquad
p_\rho^{\mathrm{interaction}}=0.1+0.8\,2\rho(1-\rho).
```

At $\rho=0,0.1,0.2$, the single-signal errors are $0.1,0.18,0.26$; interaction errors are $0.1,0.244,0.356$. Writing $g(w)$ for the rule applied to observed signals,

```math
\Pr(Y=1\mid W=w,Z=z)=
\begin{cases}
1-p_\rho,&g(w)=1,\\
p_\rho,&g(w)=0.
\end{cases}
```

All five observed context bits remain independent and uniform, so risk can be calculated exactly from 32 contexts and two outcomes. Latent-context and channel enumeration provides an independent check.

The Bayes NLL given all observed inputs is their conditional entropy:

```math
R_\rho^*=h(p_\rho)
=-p_\rho\log p_\rho-(1-p_\rho)\log(1-p_\rho).
```

The reference $R_\rho^*$ separates unavoidable information loss from the fitted model's excess error. It depends on deployment corruption $\rho$; training-record corruption $\eta$ affects the fitted model. All methods use this common full-observation reference, so excess risk includes omitted-feature, estimation, and calibration error.

This channel changes the observed conditional action rule while preserving the input marginal. The previous nuisance-frequency experiment changed input frequencies instead; its $4.096$ reweighting bound belongs to that setting.

## 3. Absolute risk and degradation answer different questions

Let $f_\eta$ be the model selected using training labels with extra corruption $\eta$ and the fixed cleanly recorded validation set. Define

```math
\Delta_{\mathrm{train}}(\eta,\rho)
=R_\rho(f_\eta)-R_\rho(f_0),\qquad
\Delta_{\mathrm{input}}(\eta,\rho)
=R_\rho(f_\eta)-R_0(f_\eta).
```

Pair these differences within the same method, scenario, seed, and sample size. Absolute risk measures prediction quality; degradation measures sensitivity from each model's starting point. Both positive and negative changes carry information.

A useful identity explains why smaller degradation need not mean better predictions. For a fixed fitted model, let $a_f(w,z)$ be the probability it assigns to the observed-rule action $g(w)$. The observed input distribution is uniform for every $\rho$, so

```math
R_\rho(f)-R_0(f)
=(p_\rho-0.1)\,
\mathbb E_{W,Z}\!\left[\log\frac{a_f(W,Z)}{1-a_f(W,Z)}\right].
```

A less confident model can have a smaller degradation slope while starting with worse clean risk. A uniform predictor has zero degradation and constant risk $\log 2$. The ideal clean predictor assigns $0.9$ to $g(w)$, has clean risk $h(0.1)$, and has degradation $(p_\rho-0.1)\log9$. In the interaction case at $\rho=0.2$, its risk is $h(0.1)+0.256\log9\gt \log2$. This reversal identifies calibration to the deployment channel as a distinct source of improvement.

Extra label corruption can likewise move fitted probabilities closer to the deployment conditional distribution. The combination of clean risk, corrupted risk, Bayes excess, and paired degradation reveals whether an observed gain comes from better estimation, more suitable confidence, or both.

## 4. A compact map of the evidence

| Dimension | Purpose of the measurement |
|---|---|
| Prediction generalization | Exact population risk measures how learned probabilities perform on fresh decisions |
| Nuisance-frequency shift | Reweighting familiar contexts tests whether irrelevant subdivisions make predictions sensitive to their frequency |
| Training-label robustness | Additional recording flips test how effectively state pooling uses imperfect observations |
| Deployment-input robustness | Signal flips and the channel's Bayes floor separate information loss from avoidable prediction error |
| Sample and selection variability | Across-seed SD and 90th percentile describe variation in repeated fits and relatively difficult repetitions |
| Representation recovery | Essential-feature retention and minimal-feature recovery distinguish sufficient information from unnecessary subdivisions |
| Statistical sample efficiency | The frozen learning-curve threshold measures how much clean training data reaches the chosen risk target |
| Computation | Separate operational timing and operation counts locate savings in validation and prediction |

The 30 seeds vary training and validation data, allowing fitting and selection variability to be examined together. Exact population evaluation removes test-sampling noise. Feature recovery adds a complementary structural question: the model may retain every needed feature while still carrying unnecessary nuisance distinctions.

## 5. Complexity and timing remain separate

Counting fits these models in a direct pass. Statistical learning curves describe improvement with more data; the earlier operational benchmark supplies wall-clock costs. The robustness study shares fitted banks to make the noise comparisons precisely paired.

For $d$ binary features, $n$ training observations, and fixed action count $K$, fitting all projections still costs $O(n(d+1)2^d)$. Direct validation skips training-loss scoring; the regularized selectors compute that loss from sufficient counts, then validate their shortlist. Validation work can decrease from $O(m(d+K)2^d)$ to at most $O(mL(d+K))$, but the training search remains exponential in $d$.

Sparse model storage has at most $\min(n2^d,3^d)$ observed state entries over the full candidate bank, plus action counts, projected keys, and container overhead. These state counts describe structure; allocated bytes also depend on the containers. Once selection finishes, the chosen model alone can be retained for prediction.

**Scope.** The derivations use independent uniform inputs, symmetric independent corruption, a validation set with base outcome noise only, and frozen deployment models. The evidence concerns these controlled decisions and pointwise paired comparisons. Across-seed SD and percentiles describe empirical variability rather than formal neighboring-sample stability; timing and sample-efficiency figures retain their earlier clean-data scope. This keeps the mathematical findings tied to their tested setting while making the mechanisms easy to inspect.
