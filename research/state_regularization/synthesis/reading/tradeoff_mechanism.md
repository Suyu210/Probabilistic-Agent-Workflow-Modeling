# Effective exposure and retained predictive contrast

Reading edition of the [frozen v1.1.0 source](https://github.com/Suyu210/Probabilistic-Agent-Workflow-Modeling/blob/v1.1.0/research/state_regularization/tradeoff_mechanism.md). Only mathematical rendering syntax and relative links have been adapted.

The stable quantity behind the confidence path is **effective rule-change exposure**: the probability that a decision is assigned to the perturbed environment and its underlying action rule changes. Denote it by $u$. The preference weight $\beta$ becomes a way to realize a chosen exposure under a specified channel, while the confidence parameter $\lambda$ controls how much predictive contrast survives.

This gives a mechanism to test before inspecting results: symmetric binary exposure $u$ should attenuate predictive contrast by $1-2u$. Uniform confidence shrinkage attenuates it by $1-\lambda$. Matching these two operations yields $\lambda=2u$.

## 1. An event probability provides the common horizontal axis

Let the decision enter the reference perturbation channel with probability $\beta$, and let that channel reverse its underlying rule with probability $\delta$. Then

```math
u=\Pr(\text{perturbed environment and rule reversal})=\beta\delta.
```

For independent flips of input bits with probability $\rho$, the established rules give

```math
\delta_{\mathrm{single}}(\rho)=\rho,\qquad
\delta_{\mathrm{XOR}}(\rho)=2\rho(1-\rho).
```

The intrinsic action noise is kept separate: $u$ measures changes in the underlying rule, rather than disagreements caused by its original outcome noise. Equal $\beta$ can therefore represent different perturbation exposure in the two scenarios; equal $u$ aligns the same event probability.

To compare channels at a chosen exposure, set $\beta=u/\delta$ analytically. All quantities on the right are defined by the channel before the data are fitted. This alignment requires no estimated scale factor or curve fitting.

## 2. Binary channel matching removes dependence on intrinsic noise

Suppose the clean conditional rule has symmetric intrinsic error $e\lt 1/2$, so a matched clean predictor assigns probability $1-e$ to the rule's action. After effective exposure $u$, the conditional error is

```math
e_u=e(1-u)+(1-e)u=e+(1-2e)u.
```

The confidence layer instead predicts error

```math
e_\lambda=(1-\lambda)e+\lambda/2
=e+(1/2-e)\lambda.
```

Equating the conditional probabilities cancels the intrinsic-error factor:

```math
\boxed{\lambda^*=2u},\qquad 0\leq u\leq1/2.
```

Thus the relation holds for every matched intrinsic error below one half, not just the earlier value $e=0.1$. At $e=1/2$ the predictor is already uniform and shrinkage has no effect.

Log loss supplies a second interpretation. The risk at actual exposure $v$ of a predictor designed for exposure $u$ is

```math
R_v(u)=\mathrm{CE}(e_v,e_u)
=h(e_v)+D_{\mathrm{KL}}\!\left(\mathrm{Bern}(e_v)
\,\|\,\mathrm{Bern}(e_u)\right).
```

The difference from optimal risk is exactly the information mismatch between the actual and designed channels. Intrinsic noise changes the attainable risk and the cost of a mismatch; it leaves the ideal contrast-matching law unchanged.

For the uniform-input single-signal and XOR mechanisms, there is a stronger invariance. Equal $u$ produces the same population distribution of observed context and action within a scenario: observed contexts stay uniform and their conditional error is $e_u$. Consequently, any fixed fitted predictor has the same population objective under channel settings with the same $u$. A matched clean predictor is needed only for the closed-form optimum $\lambda=2u$. Finite augmented validation samples can produce different estimated optima even when their population objectives coincide.

## 3. The same relation is an eigenvalue identity

For binary action probabilities, write the symmetric rule-confusion operator as

```math
T_u=\begin{pmatrix}1-u&u\\u&1-u\end{pmatrix}.
```

The uniform mode has eigenvalue one. The contrast between the two action probabilities has eigenvalue $1-2u$. Meanwhile, with $\Pi=\tfrac12\mathbf1\mathbf1^\top$, confidence shrinkage is

```math
S_\lambda=(1-\lambda)I+\lambda\Pi.
```

It preserves the uniform mode and multiplies contrast by $1-\lambda$. The equality $T_u=S_{2u}$ gives the probability derivation a linear-algebra interpretation: the confidence layer matches the amount of surviving decision signal.

The input channel has a related spectral description. On independent fair binary inputs, a parity of $r$ independently perturbed bits is an eigenfunction of the bit-flip operator with eigenvalue $(1-2\rho)^r$. Its rule-reversal probability is

```math
\delta_r(\rho)=\frac{1-(1-2\rho)^r}{2}.
```

Mixing this channel with unperturbed inputs gives mode multiplier

```math
(1-\beta)+\beta(1-2\rho)^r
=1-2\beta\delta_r=1-2u.
```

Single signal and XOR are the cases $r=1$ and $r=2$. Their common exposure axis follows from the channel eigenvalues.

## 4. Multiclass extension and richer channel structure

For $K$ actions, suppose a symmetric action-confusion channel changes the rule with probability $u$ and assigns each other action probability $u/(K-1)$. Then

```math
T_u=(1-u)I+\frac{u}{K-1}(\mathbf1\mathbf1^\top-I)
=\left(1-\frac{K}{K-1}u\right)I
+\frac{K}{K-1}u\Pi_K,
\qquad \Pi_K=\frac1K\mathbf1\mathbf1^\top.
```

Every nonuniform action mode has the same multiplier. A matched clean predictor therefore admits the exact confidence parameter

```math
\lambda^*=\frac{K}{K-1}u,
\qquad 0\leq u\leq\frac{K-1}{K}.
```

This formula identifies the structural requirement for a single scalar: all relevant contrasts are attenuated equally. A heterogeneous or asymmetric channel can have several distinct eigenvalues and a nonuniform stationary distribution. Its mechanism is then described by an operator with several modes. Uniform scalar shrinkage supplies one common contraction, while mode-specific correction would track the corresponding eigenvalues. Likewise, a true input rule containing several parity orders can receive different attenuations from the same input channel. This distinction predicts when the one-scalar description will be exact and when a richer correction will be useful.

## 5. The Pareto property is more general than the symmetric-channel formula

For any number of actions and any fixed perturbation distribution, let $C(\lambda)$ and $P(\lambda)$ be the clean and perturbed empirical log losses of a fixed base model. Each correct-label probability is affine in $\lambda$, so both objectives are convex. Selecting

```math
\lambda_\beta\in\arg\min_{[0,1]}\{(1-\beta)C(\lambda)+\beta P(\lambda)\}
```

orders the empirical objectives: as $\beta$ increases, selected clean loss is nondecreasing and perturbed loss is nonincreasing. The two optimality inequalities prove this directly, as shown in [the trade-off derivation](tradeoff_theory.md). This ordering needs no binary symmetry. Symmetry adds the stronger interpretation that the scalar optimum matches a known channel attenuation.

The 0.01 clean-NLL budget is a user-facing operating preference, measured in nats per decision. It chooses an affordable location on the path. Evidence for the mechanism comes from independently specified channel identities and invariance checks; the budget does not determine those identities.

## 6. A direct invariance test

Use the same exposures $u\in\{0,0.025,0.05,0.075,0.1\}$ under reference noise strengths $\rho\in\{0.1,0.2,0.3\}$. The channel probabilities are:

| Reference bit-flip probability | Single-signal $\delta$ | XOR $\delta$ |
|---:|---:|---:|
| 0.1 | 0.1 | 0.18 |
| 0.2 | 0.2 | 0.32 |
| 0.3 | 0.3 | 0.42 |

For every condition compute $\beta=u/\delta$ before fitting. The proposed maximum exposure is feasible for all six channels. The resulting ideal shrinkages are always $0,0.05,0.10,0.15,0.20$.

1. **Check the identities exactly.** Use matched binary predictors at several fixed intrinsic errors below one half; verify $\lambda=2u$ and the cross-entropy formula. A small symmetric multiclass example verifies the factor $K/(K-1)$.
2. **Check the learned method on fresh data.** Use seeds 600–629, training sizes 100 and 1,000, validation size 100, and no extra training-record corruption for the primary experiment. Select the representation once and share the resulting base and validation records across channel settings.
3. **Measure agreement on the specified scale.** Report shrinkage differences across reference strengths at the same $u$, deviations from $2u$, and population risk under the common exposure distribution. Use the theoretical axis and slope directly. Within a fitted base, differences across channels isolate finite validation augmentation effects; deviation from $2u$ also includes base estimation error.
4. **Freeze first, evaluate second.** All channel settings, analytic weights, fitted representations, and empirical confidence solutions precede population evaluation. Preserve the full curves and paired differences.

An optional training-noise condition has its own explicit prediction. For a base that has learned additional symmetric recording noise $\eta$, contrast matching gives $\lambda=[2(u-\eta)/(1-2\eta)]_{[0,1]}$, where the brackets denote clipping. At $\eta=0.2$, every proposed exposure $u\leq0.1$ selects zero in the ideal model. The zero plateau is therefore a predicted consequence of the channel already present in the base confidence.
