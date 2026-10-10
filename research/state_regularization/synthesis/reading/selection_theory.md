# Why a penalty path can help or hurt validation selection

Reading edition of the [frozen v1.1.0 source](https://github.com/Suyu210/Probabilistic-Agent-Workflow-Modeling/blob/v1.1.0/research/state_regularization/selection_theory.md). Only mathematical rendering syntax and relative links have been adapted.

The follow-up isolates one question from the pilot: does using training data to narrow the models offered to validation improve selection when validation data are scarce? It keeps the fitted models, add-one smoothing, and coefficient grid unchanged. The analysis below uses standard finite-class selection arguments; it is an explanation of the comparison, not a new theorem.

## Two selectors, one fitted candidate bank

Condition on a realized training sample of size $n$. Let $F$ be the resulting bank of 32 probability models, one for each subset of five binary context fields. Write $R(f)$ for a fitted model's population negative log-likelihood (NLL), and $\widehat R_V(f)$ for its mean NLL on an independent validation sample of size $m$.

For each prespecified coefficient $c$, training alone selects

```math
f_c\in\arg\min_{f\in F}
\left[\widehat R_{\mathrm{train}}(f)+cC(f)/n\right].
```

The **penalty shortlist** is the set of distinct models $P=\{f_c:c\in G\}\subseteq F$, where $G=\{0,0.1,0.3,1,3,10,30,100\}$. Direct validation selects $\widehat f_F\in\arg\min_F\widehat R_V$; the regularized method selects $\widehat f_P\in\arg\min_P\widehat R_V$. Deterministic tie-breaking does not affect the bounds below. Although the implementation stores validation scores with every fitted candidate, construction of $P$ uses no validation scores.

There are only six possible complexities: $1,2,4,8,16,32$. Within a fixed complexity, every model receives the same penalty, so the training-loss minimizer with the fixed tie-break is the only one that can enter the path. Thus $1\leq |P|\leq 6$, despite the eight coefficient values. Some complexities may never win, and the finite grid may omit winners obtainable at other coefficients.

Increasing $c$ cannot increase the selected complexity: adding the two optimality inequalities for $c_1\lt c_2$ gives $(c_2-c_1)(C(f_{c_2})-C(f_{c_1}))\leq0$. This does not require training NLL to decrease with state count. In this study it need not decrease, because fitting uses a fixed pseudocount in every state, and refinement changes the effective smoothing.

## An exact decomposition of the risk difference

Define the following quantities using population risk only for retrospective diagnosis:

```math
\begin{aligned}
A&=\min_{f\in P}R(f)-\min_{f\in F}R(f),\\
E_P&=R(\widehat f_P)-\min_{f\in P}R(f),\\
E_F&=R(\widehat f_F)-\min_{f\in F}R(f).
\end{aligned}
```

All three are nonnegative. The measured paired difference is exactly

```math
D=R(\widehat f_P)-R(\widehat f_F)=A+E_P-E_F.
```

$A$ is the cost of excluding candidates from validation. $E_P$ and $E_F$ are the errors made by finite validation samples within their respective sets. A negative $D$ favors the penalty method. It occurs exactly when $E_F-E_P\gt A$: the reduction in selection error must exceed the shortlist's restriction cost. A smaller candidate set alone proves no superiority, and $E_P$ need not be smaller than $E_F$ in every repeat.

## What an elementary validation bound says

With $K$ fixed actions and add-one smoothing, every fitted model satisfies

```math
q_f(a\mid s)=\frac{N_{s,a}+1}{N_s+K}\geq\frac1{n+K}.
```

Consequently, the log loss lies in $[0,B]$, where $B=\log(n+K)$ and $K=2$ here. Conditional on training, apply Hoeffding's inequality and a union bound to any training-determined set $S$ of $M$ fitted models. With validation probability at least $1-\delta$,

```math
\sup_{f\in S}|\widehat R_V(f)-R(f)|
\leq\epsilon_M,
\qquad
\epsilon_M=B\sqrt{\frac{\log(2M/\delta)}{2m}}.
```

On this event, writing $f_S^*\in\arg\min_SR$, validation minimization yields

```math
R(\widehat f_S)
\leq\widehat R_V(\widehat f_S)+\epsilon_M
\leq\widehat R_V(f_S^*)+\epsilon_M
\leq\min_{f\in S}R(f)+2\epsilon_M.
```

Thus a smaller shortlist has a smaller worst-case selection-error bound, but the bound omits $A$ when comparing it with the full bank. To assert both the $P$ and $F$ bounds simultaneously at confidence $1-\delta$, assign each failure probability $\delta/2$. Independence between the two selectors is unnecessary; independence of validation from training is necessary. The numerical bounds are conservative and are not predicted experimental error bars.

For a fixed training sample and finite bank, validation errors tend to zero as $m$ grows. The resulting risk difference tends to $A\geq0$. This gives a useful limiting interpretation: if the shortlist excludes the best fitted model, unlimited validation favors the full bank. Any finite-validation advantage must be demonstrated rather than inferred from the penalty formula.

## A small follow-up that measures every term

The synthetic distribution is fully specified: all five context bits $x\in\{0,1\}^5$ are independent and uniform. Let $p(x)$ be $0.9$ when the single-signal or XOR rule returns one, and $0.1$ otherwise. After both selectors are frozen, compute each fitted model's exact population risk:

```math
R(f)=\frac1{32}\sum_{x\in\{0,1\}^5}
\left[-p(x)\log q_f(1\mid x)
-(1-p(x))\log q_f(0\mid x)\right].
```

This enumerates 32 contexts and two outcomes instead of drawing a Monte Carlo test set. It removes finite-test noise, while retaining training and validation randomness. Population scores and oracle minima must not choose a coefficient, feature subset, or reported favorable condition. The distributional optimum is binary entropy, $-0.1\log0.1-0.9\log0.9\approx0.32508$; every exact fitted-model risk is at least this value.

The fixed design uses both scenarios, training sizes 100 and 1,000, validation sizes 20, 100, and 500, three nuisance bits, and seeds 100–129: $2\times2\times3\times30=360$ conditions. Each of the 12 design cells has 30 paired repeats. Shared training and validation prefixes across sample sizes make cells dependent; 360 conditions are not 360 independent replicates. Seeds 0–4 from the pilot remain separate.

For every condition, record $D,A,E_P,E_F$, selected complexity, and the number of distinct path models. These quantities distinguish three possible findings without enlarging the project: the shortlist helps finite validation, it loses useful candidates, or both effects nearly cancel. No result establishes performance on actual workflows or execution reliability.
