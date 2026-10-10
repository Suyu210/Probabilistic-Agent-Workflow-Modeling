# Choosing a clean–robust operating point

Reading edition of the [frozen v1.1.0 source](https://github.com/Suyu210/Probabilistic-Agent-Workflow-Modeling/blob/v1.1.0/research/state_regularization/tradeoff_theory.md). Only mathematical rendering syntax and relative links have been adapted.

The confidence layer turns a qualitative preference into a single control: how much clean prediction quality to exchange for lower loss on perturbed inputs. This study traces that control while keeping the selected state representation and its fitted counts fixed. It also tests a practical rule: choose the strongest point on the fixed path whose clean validation NLL stays within 0.01 of the clean-calibrated starting point.

## 1. One convex path, two interpretable losses

Write $C(\lambda)$ for clean validation NLL and $P(\lambda)$ for validation NLL after the reference augmentation. Both are computed from the same fixed base model

```math
q_\lambda(a\mid x)=(1-\lambda)q(a\mid x)+\lambda/K,
\qquad 0\leq\lambda\leq1.
```

Their cached terms have the form $-w\log[p+\lambda(1/K-p)]$, whose second derivative is nonnegative. Thus

```math
\lambda_\beta\in\arg\min_{\lambda\in[0,1]}
F_\beta(\lambda),\qquad
F_\beta=(1-\beta)C+\beta P
```

is a convex scalar problem for every $\beta$. The six fixed weights are $0,0.1,0.25,0.5,0.75,1$. They reweight one cache; the base model is selected and fitted only once per data realization.

**The empirical trade-off is ordered.** For $\beta_1\lt \beta_2$, define $\Delta C=C(\lambda_{\beta_2})-C(\lambda_{\beta_1})$ and similarly $\Delta P$. The two optimality inequalities give

```math
(1-\beta_1)\Delta C+\beta_1\Delta P\geq0,
\qquad
(1-\beta_2)\Delta C+\beta_2\Delta P\leq0.
```

Together they imply $\Delta C\geq0$ and $\Delta P\leq0$. Increasing the perturbation weight therefore moves along a clean-cost/perturbed-benefit path. For $0\lt \beta\lt 1$, each exact optimum is Pareto efficient: another confidence value cannot improve one objective while leaving the other no worse.

If $C$ and $P$ have unique minimizers $\lambda_C$ and $\lambda_P$, then $\lambda_\beta$ stays between them and moves toward $\lambda_P$ as $\beta$ increases. Its direction follows the endpoint optima: increasing when $\lambda_P\gt \lambda_C$, decreasing when the inequality reverses. Boundary solutions can produce constant intervals. A flat objective uses the existing zero-shrinkage tie rule.

At a unique interior optimum, implicit differentiation of $(1-\beta)C'+\beta P'=0$ gives

```math
\frac{d\lambda_\beta}{d\beta}
=\frac{C'(\lambda_\beta)-P'(\lambda_\beta)}
{(1-\beta)C''(\lambda_\beta)+\beta P''(\lambda_\beta)}.
```

Where the loss path moves, its slope is

```math
\frac{dP}{dC}=-\frac{1-\beta}{\beta}.
```

This gives $\beta$ a direct meaning: it sets the marginal amount of perturbed-loss reduction required to justify a unit of clean-loss increase. For example, the slope is $-3$ at $\beta=0.25$ and $-1$ at $\beta=0.5$.

## 2. Exact population curves for the ideal binary model

Take base error $e=0.1$ and an ideal clean predictor assigning probability $1-e=0.9$ to the observed-rule action. Let $\delta$ be the probability that input corruption reverses that rule: $\delta=\rho$ for a single signal and $\delta=2\rho(1-\rho)$ for XOR. At the reference $\rho_{\mathrm{ref}}=0.2$, these values are $0.2$ and $0.32$.

Define $a=(1-2e)\delta=0.8\delta$. The reference channel has error $e+a$, while the clean/reference mixture with weight $\beta$ has error $e_\beta=e+a\beta$. Shrinkage predicts error $e+0.4\lambda$, giving

```math
\lambda_\beta^*=2\beta\delta,\qquad
C_\beta=\mathrm{CE}(e,e_\beta),\qquad
P_\beta=\mathrm{CE}(e+a,e_\beta),
```

where $\mathrm{CE}(p,t)=-p\log t-(1-p)\log(1-t)$. These formulas supply the entire ideal trade-off curve, including the clean cost and perturbed benefit at each fixed grid point:

| $\beta$ | Single-signal $\lambda^*$ | XOR $\lambda^*$ |
|---:|---:|---:|
| 0 | 0 | 0 |
| 0.1 | 0.04 | 0.064 |
| 0.25 | 0.10 | 0.16 |
| 0.5 | 0.20 | 0.32 |
| 0.75 | 0.30 | 0.48 |
| 1 | 0.40 | 0.64 |

Training-label noise can create a useful zero-shrinkage plateau. If an ideal large-sample base has learned recording error $e_\eta=0.1+0.8\eta$, its path becomes

```math
\lambda_\beta^*
=\left[\frac{e+a\beta-e_\eta}{0.5-e_\eta}\right]_{[0,1]}.
```

For the study's $\eta=0.2$, shrinkage starts only above $\beta=\eta/\delta$: the single-signal path remains at zero throughout the grid, and the XOR path activates above $0.625$. A zero solution can therefore mean the base confidence already supplies the desired amount of caution.

## 3. Actual environment frequency and reference strength

The design weight $\beta$, actual environment fraction $\gamma$, and per-bit noise strength $\rho$ play separate roles. The experiment compares all frozen predictors at each common $\gamma\in\{0,0.25,0.5,0.75,1\}$, using the same reference-noise environment with strength $0.2$.

For the ideal clean base and actual mixture fraction $\gamma$, the risk of the predictor designed with $\beta$ is

```math
R_\gamma(\beta)
=\mathrm{CE}(e_\gamma,e_\beta)
=h(e_\gamma)
+D_{\mathrm{KL}}\!\left(\mathrm{Bern}(e_\gamma)
\,\|\,\mathrm{Bern}(e_\beta)\right).
```

Thus the cost of choosing an operating point for the wrong mixture is exactly a Bernoulli KL divergence. Matching $\beta=\gamma$ attains the shared-predictor optimum. Near that match,

```math
R_\gamma(\beta)-h(e_\gamma)
=\frac{a^2}{2e_\gamma(1-e_\gamma)}(\beta-\gamma)^2
+O(|\beta-\gamma|^3).
```

This also explains why weighted risks must be compared at a common $\gamma$: changing the evaluation mixture changes the prediction problem and its Bayes floor.

The additional $\rho=0.3$ test changes noise strength beyond the calibration reference. Its single-signal and XOR rule-flip probabilities are $0.3$ and $0.42$, giving action errors $0.34$ and $0.436$. For an ideal clean base, exact matching would require reference-path weights $\delta_{0.3}/\delta_{0.2}=1.5$ and $1.3125$. Within the fixed $[0,1]$ path, the strongest endpoint is consequently best for this pure stress environment, while a residual confidence mismatch remains. This quantifies what the stronger-noise check is testing.

## 4. Convert a clean-loss budget into an operating point

For the ideal clean base, the clean NLL increase is

```math
D(\beta)=C_\beta-h(e)
=D_{\mathrm{KL}}\!\left(\mathrm{Bern}(e)
\,\|\,\mathrm{Bern}(e+a\beta)\right),
\qquad
D'(\beta)=\frac{a^2\beta}{(e+a\beta)(1-e-a\beta)}.
```

It is continuous and strictly increasing for positive $\beta$. A budget $\tau$ therefore has a unique interior inverse whenever $0\lt \tau\lt D(1)$. Solve $\mathrm{KL}(e\Vert t_\tau)=\tau$ on $[e,e+a]$ and set $\beta_{\mathrm{budget}}=(t_\tau-e)/a$, capped at one when the full path is affordable. At $e=0.1$, the root can equivalently be found from

```math
t_\tau(1-t_\tau)^9=0.1(0.9)^9\exp(-10\tau),
\qquad t_\tau\geq0.1.
```

For the frozen budget $\tau=0.01$, $t_\tau=0.1476755393$ and the confidence cap is $\lambda=0.1191888482$:

| Ideal scenario | Continuous $\beta$ cap | Largest affordable fixed-grid $\beta$ |
|---|---:|---:|
| Single signal | 0.2979721206 | 0.25 |
| XOR | 0.1862325754 | 0.1 |

For small budgets, $\beta_{\mathrm{budget}}\approx\sqrt{2e(1-e)\tau}/a$ supplies a convenient local approximation. The exact inversion above is used for the displayed values.

The implemented rule uses clean validation NLL relative to its own $\beta=0$ calibrated optimum. The empirical monotonicity result makes affordable grid points a prefix; choosing its largest member gives the smallest perturbed validation loss among the affordable path points. In particular, its reference is the clean-calibrated model rather than the unshrunk state model. Both are retained in the comparisons.

## 5. Compute a whole path from one prediction cache

The zero-flip mask supplies both the clean probability and part of the reference distribution. Predicting all four masks once therefore gives a $4m$-entry cache for every $\beta$. Only the weights change between path points.

With the frozen six-point grid, separately constructing every cache would require $m$ predictions for $\beta=0$ and $4m$ for each of the other five values: $21m$ predictions in total. The shared cache uses $4m$, an **80.95% reduction in cache prediction calls**, or a factor of **5.25**. For $m=100$, this is 400 calls instead of 2,100.

Writing $B$ for the number of path points and $s$ for selected features, shared construction costs $O(m(s+K))$ instead of $O(Bm(s+K))$. Reweighting and scalar solving still cost $O(Bm\log(1/\varepsilon))$, and choosing the affordable endpoint costs $O(B)$. The original state-fitting cost is unchanged. Thus the reusable cache removes repeated model predictions while keeping the mathematical selection problem identical; the separate timing experiment measures how much of the complete runtime this saves.

The probability and weight arrays require $O(m)$ memory, with $O(B)$ small result records. A naive implementation that builds and discards one cache at a time also has $O(m)$ peak cache memory; the shared path's direct advantage is reuse of computation.

**Interpretation.** Convexity, empirical Pareto ordering, and the budget-prefix property apply to the fixed validation objectives with exact optimization; numerical checks allow the solver tolerance. The explicit cross-entropy, KL, and budget values describe the ideal population model. Measured population paths test how those mechanisms carry over to finite samples. The same 100 records are reused for state selection and path construction, so the 0.01 rule is an empirical validation budget. Every representation, confidence value, and budget choice is fixed before the population evaluations.
