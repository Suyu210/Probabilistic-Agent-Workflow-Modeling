# Separate state selection from confidence selection

Reading edition of the [frozen v1.1.0 source](https://github.com/Suyu210/Probabilistic-Agent-Workflow-Modeling/blob/v1.1.0/research/state_regularization/confidence_theory.md). Only mathematical rendering syntax and relative links have been adapted.

State regularization pools irrelevant distinctions so that each probability estimate uses more observations. Confidence regularization adds a second, inexpensive control: after choosing the representation, move its action probabilities partway toward uniform. The two controls address different quantities—how much information to retain, and how strongly to trust the resulting prediction.

For $K$ actions, freeze the fitted base predictor $q$ and define

```math
q_\lambda(a\mid x)=(1-\lambda)q(a\mid x)+\lambda/K,
\qquad 0\leq\lambda\leq1.
```

Only one scalar is selected for the entire predictor. Counts, feature subsets, and the previously selected representation stay fixed.

## A small convex optimization problem

Let $(p_j,w_j)$ denote cached correct-label probabilities and normalized nonnegative weights from validation. Write $u=1/K$ and $q_{\lambda,j}=p_j+\lambda(u-p_j)$. The objective and its derivatives are

```math
\begin{aligned}
L(\lambda)&=-\sum_jw_j\log q_{\lambda,j},\\
L'(\lambda)&=-\sum_jw_j\frac{u-p_j}{q_{\lambda,j}},\\
L''(\lambda)&=\sum_jw_j\frac{(u-p_j)^2}{q_{\lambda,j}^2}\geq0.
\end{aligned}
```

Add-one base probabilities are positive, so these expressions remain finite on $[0,1]$. A nonuniform probability with positive weight makes the objective strictly convex. Endpoint derivatives locate boundary solutions: choose zero if $L'(0)\geq0$, one if $L'(1)\leq0$, and otherwise solve the unique interior derivative zero. A flat objective uses the fixed tie rule $\lambda=0$.

Bisection halves the derivative-root bracket every iteration. After $t$ halvings its width is at most $2^{-t}$, so 20 iterations reach the prescribed width $10^{-6}$. The midpoint error is at most half the final width. This gives a concrete optimization-convergence guarantee for the new scalar step.

The cached probabilities make each derivative pass linear in cache length. For $m$ validation records, the clean objective has $m$ entries and the augmented objective has at most $4m$ entries. Once cached, solving costs $O(m\log(1/\varepsilon))$ for tolerance $\varepsilon$; it requires no repeated model fitting.

## The objective balances clean and perturbed decisions

The robust objective uses weight $1-\beta$ on original validation examples and $\beta$ on their exact binary-channel augmentation. Each of the two potential signal fields is independently flipped with reference probability $\rho_{\mathrm{ref}}$. All augmented examples retain their recorded validation action.

After combining the original example with the no-flip augmentation, the four mask weights per validation record are

```math
\begin{aligned}
v_{00}&=(1-\beta)+\beta(1-\rho_{\mathrm{ref}})^2,\\
v_{01}=v_{10}&=\beta\rho_{\mathrm{ref}}(1-\rho_{\mathrm{ref}}),\\
v_{11}&=\beta\rho_{\mathrm{ref}}^2.
\end{aligned}
```

They sum to one and are divided by $m$ in the complete cache. The frozen values are $\beta=0.5$ and $\rho_{\mathrm{ref}}=0.2$. The clean confidence control sets $\beta=0$. Computing this empirical expectation uses observed labels and model predictions; exact population action probabilities enter only the later evaluation.

## An exact solution explains the intended gain

Suppose an ideal clean binary predictor assigns $0.9$ to the action indicated by the observed rule. A signal channel flips that rule with probability $\delta$: $\delta=\rho$ for a single signal and $\delta=2\rho(1-\rho)$ for XOR. The corrupted conditional error is $0.1+0.8\delta$.

The clean/perturbed population mixture therefore has error $0.1+0.8\beta\delta$. Shrinkage changes the correct-rule probability from $0.9$ to $0.9-0.4\lambda$. Matching the mixture's conditional probability gives

```math
\lambda^*=2\beta\delta.
```

At the frozen reference channel this yields $\lambda^*=0.2$ for single signal and $\lambda^*=0.32$ for XOR. The derivation connects confidence strength directly to how often input noise reverses the underlying decision rule. The empirical optimizer estimates the useful confidence level from the weighted validation objective.

For this single frozen predictor, the environment is unobserved and both channels have the same uniform input marginal. Its optimal mixture risk is therefore

```math
R^*_{\mathrm{mix}}=h(p_{\mathrm{mix}}),\qquad
p_{\mathrm{mix}}=(1-\beta)\,0.1+\beta p_{\mathrm{ref}}
=0.1+0.8\beta\delta.
```

The frozen settings give $p_{\mathrm{mix}}=0.18$ for single signal and $0.228$ for XOR. The smaller quantity $(1-\beta)h(0.1)+\beta h(p_{\mathrm{ref}})$ corresponds to a predictor told which channel generated each decision. The mixture-risk comparison uses the shared predictor, so $h(p_{\mathrm{mix}})$ is its appropriate achievable reference.

This balance has a clean-risk cost as well as a noisy-input benefit. Starting from the ideal clean predictor, define

```math
C(\lambda)=-0.9\log(0.9-0.4\lambda)-0.1\log(0.1+0.4\lambda).
```

Its first derivative is zero at $\lambda=0$ and its second derivative there is $16/9$. Thus the clean loss initially rises quadratically, $C(\lambda)-C(0)=\tfrac89\lambda^2+O(\lambda^3)$. Under channel error $0.1+0.8\delta$, the initial derivative instead equals $-\tfrac{32}{9}\delta$: a small shrinkage gives a first-order benefit. The fixed mixture objective makes this trade-off explicit, and the results should show clean, noisy, and mixture risks together.

## Prediction structure and computational benefits

For any pair of actions,

```math
q_\lambda(a\mid x)-q_\lambda(b\mid x)
=(1-\lambda)\,[q(a\mid x)-q(b\mid x)].
```

Every action ranking, including existing ties, is preserved for $\lambda\lt 1$. At $\lambda=1$ all actions tie. Confidence regularization can therefore improve probability quality while preserving the base model's next-action choices. Record endpoint cases explicitly.

For positive shrinkage, $q_\lambda(a\mid x)\geq\lambda/K$, giving the pointwise loss bound $-\log q_\lambda(a\mid x)\leq\log(K/\lambda)$. This directly limits the loss of an overconfident wrong prediction.

The extra deployed state is one scalar. Prediction adds $O(K)$ arithmetic to the base $O(s+K)$ cost, where $s$ is the number of selected features. Training still fits the original candidate bank; the new work is a small validation cache and a one-dimensional solve. Operational timing separates base fitting/selection, cache construction, scalar optimization, and prediction so these costs remain visible.

**Data assumption.** The same 100 validation records are reused sequentially for representation and confidence selection. Augmentation supplies a weighted empirical objective, not additional independent observations. The scope is the frozen symmetric-channel experiment; comparisons on new seeds and separately reported clean/noisy risks assess the resulting combined selector.
