# Retaining alternatives at the same state complexity

Reading edition of the [frozen v1.1.0 source](https://github.com/Suyu210/Probabilistic-Agent-Workflow-Modeling/blob/v1.1.0/research/state_regularization/expansion_theory.md). Only mathematical rendering syntax and relative links have been adapted.

The earlier validation study identified a specific weakness: a penalty assigns the same cost to every representation with the same number of binary features, so the training-loss winner can exclude a representation with better population risk. This follow-up changes only that screening step. It also separates predictive generalization, statistical learning with more samples, and computational cost.

The fixed coefficient grid, add-one smoothing, feature bank, and earlier results remain unchanged. This is a small finite-state algorithm study; it does not establish generalization to new workflow domains or reliable macro execution.

## 1. A fixed top-two extension

Let $F$ contain the $2^d$ fitted models indexed by subsets of $d$ binary features. A subset of size $s$ has full parameter count $C_s=2^s(K-1)$ for $K$ actions. Training alone selects a model for each coefficient in the original grid:

```math
f_c\in\arg\min_{f\in F}
\left[\widehat L_T(f)+cC(f)/n\right],
\qquad G=\{0,0.1,0.3,1,3,10,30,100\}.
```

Let $J$ be the set of feature counts visited by that penalty path. For each $s\in J$, rank all size-$s$ models by training NLL, breaking ties deterministically by their feature tuple. Keep the first $r$ models, or the whole group when it contains fewer than $r$:

```math
P_r=\bigcup_{s\in J}\mathrm{TopTrain}_r(F_s),
\qquad
\widehat f_r\in\arg\min_{f\in P_r}\widehat L_V(f).
```

Validation remains independent of training. Population risks, shifted risks, and group risks are used only after selection. Set $r=2$ before the new experiment; do not tune it on these outcomes. The $r=1$ implementation must reproduce the earlier selector, including deterministic ties. The selected coefficient can still describe the original penalty path, but the second-ranked model need not itself minimize a penalized objective for any coefficient: this extension is a screening-and-validation rule.

The nesting and pool-size bounds are

```math
P_1\subseteq P_2\subseteq F,
\qquad
|P_r|=\sum_{s\in J}\min\!\left(r,{d\choose s}\right)
\leq\min\!\left(2^d,r(d+1)\right).
```

For five features, top two retains at most ten models, because the size-zero and size-five groups each contain only one. The realized pool can be smaller because some complexities are absent from the finite penalty path. In particular, top two does not recover a good candidate at a complexity the original path never visits, and it can still exclude the third-ranked model at a visited complexity.

## 2. What the extension guarantees

Condition on the fitted training bank. Write $R(f)$ for population NLL under the same distribution that generates validation data, and define

```math
A_r=\min_{f\in P_r}R(f)-\min_{f\in F}R(f),
\qquad
E_r=R(\widehat f_r)-\min_{f\in P_r}R(f).
```

Both terms are nonnegative. Pool nesting gives the deterministic guarantee $A_2\leq A_1$, but the selected-risk change is

```math
R(\widehat f_2)-R(\widehat f_1)
=(A_2-A_1)+(E_2-E_1).
```

The first term cannot be positive. The second can have either sign: expanding the pool gives validation more opportunities to select a poorly estimated winner. Therefore the extension cannot guarantee lower selected risk, lower selected complexity, or faster execution in every repeat. Report restriction cost and selection error separately so their cancellation is visible.

The elementary finite-class bound from the previous note still applies. With add-one smoothing, losses lie in $[0,B]$, where $B=\log(n+K)$. For any training-determined pool of $L$ models, with validation probability at least $1-\delta$,

```math
E_r\leq 2B\sqrt{\frac{\log(2L/\delta)}{2m}}.
```

This is a conservative conditional bound, not a predicted error bar. Simultaneous statements for several pools require a joint failure-probability allocation. Top two weakens this worst-case selection bound while improving the oracle restriction term. As independent validation size tends to infinity with training fixed, selection error vanishes and the lower restriction cost becomes decisive. With finite validation, the trade-off is empirical.

## 3. Generalization within and beyond the training distribution

Use the existing known conditional action rule, with two potential signal bits $u\in\{0,1\}^2$, three nuisance bits $z\in\{0,1\}^3$, and ten-percent label noise. Training and validation continue to use independent fair bits. After selection, evaluate two prespecified distributions by enumerating all 32 contexts:

- **Same distribution:** every context has probability $1/32$.
- **Nuisance-frequency shift:** signal bits remain fair; each nuisance bit independently equals one with probability $0.8$. The full-context conditional action probability remains unchanged.

For either distribution $Q$, exact population risk is

```math
R_Q(f)=\sum_{u,z}Q(u,z)
\left[-p(u)\log q_f(1\mid u,z)
-(1-p(u))\log q_f(0\mid u,z)\right].
```

The shift changes how often familiar contexts occur; it introduces no new support, new tools, new action rules, or causal intervention. Since selection uses the unshifted validation distribution, its selection bound above is not automatically a bound on shifted selection performance.

There is nevertheless a simple relation for each fixed fitted model. The density ratio obeys $Q(u,z)/P(u,z)\leq(0.8/0.5)^3=4.096$. The true conditional entropy is constant, $R^*=h(0.1)\approx0.32508$, and pointwise excess log loss is a nonnegative KL divergence. Hence

```math
R_Q(f)-R^*
\leq4.096\,[R_P(f)-R^*].
```

This bound follows directly by reweighting the nonnegative excess loss. It does not establish that one selector handles shifts better than another. If a model excludes every nuisance feature, its predictions do not depend on $z$, so this particular frequency shift leaves its population risk unchanged. Models that retain nuisance features can change risk because finite-sample estimates vary between nuisance groups. These are properties of this specified experiment, not general robustness guarantees.

Also report the worst of eight nuisance-group risks:

```math
R_z(f)=\frac14\sum_{u\in\{0,1\}^2}\ell(p(u),q_f(\cdot\mid u,z)),
\qquad R_{\mathrm{worst}}(f)=\max_z R_z(f).
```

The same enumeration computes this diagnostic without extra simulated samples. It tests uneven behavior across known groups; it does not measure performance on unseen workflow categories.

## 4. What convergence means here

These probability models are fitted by counting observations and adding fixed pseudocounts. There is no iterative optimizer and therefore no meaningful claim of fewer gradient steps, faster optimization convergence, or avoidance of local minima.

Two separate quantities can be measured:

1. **Statistical learning:** how exact excess risk $R(f)-R^*$ changes with training size. Use the same sample sizes and paired random seeds for all selectors. A finite learning curve does not by itself prove an asymptotic rate or monotone convergence for each repeat. A fixed validation size also prevents inferring that selection error must vanish merely because training size grows.
2. **Wall-clock cost:** time spent fitting candidates, computing training scores, screening, validating the permitted pool, and making predictions. Report these phases separately. End-to-end timing should exclude diagnostics, exact population-risk enumeration, result serialization, and plotting.

If using a target-risk crossing to summarize sample efficiency, define the target before inspecting results, distinguish failure to reach it from missing data, and avoid interpolating an unsupported continuous convergence time. A small learning-curve plot is sufficient for this study.

## 5. Computation and storage

Let $n$ be training size, $m$ validation size, $d$ the number of binary features, $K$ the fixed action count, $g=|G|$, and $L$ the retained candidate count. Projection to a subset $S$ costs $O(|S|)$; constructing its action probability vector costs $O(K)$. Hash-table operations are understood in their usual expected-time sense, including the cost of hashing a projected tuple.

The identity

```math
\sum_{S\subseteq[d]}|S|=d2^{d-1}
```

shows that fitting every projection costs $O(n(d+1)2^d)$ for fixed $K$. All three selection methods still fit this bank: retaining two candidates does not remove exhaustive training-bank construction. Fixed coarse and fine baselines instead fit only their one prescribed model, with no validation selection.

The new implementation computes training NLL directly from the fitted sufficient counts:

```math
\widehat L_T(f)=-\frac1n\sum_s\sum_{a:N_{s,a}\gt 0}
N_{s,a}\log\frac{N_{s,a}+1}{N_s+K}.
```

This is algebraically the same mean log loss as rescanning training examples; stable summation can change floating-point rounding at ties. It costs $O(K\sum_{S\subseteq[d]}N_{\mathrm{obs},S})$, bounded by $O(K\min(n2^d,3^d))$, and avoids repeated feature projection and prediction on the training set. Only the two shortlist selectors need training scores. Direct validation skips them. The looser $O(n(d+K)2^d)$ remains an upper bound for shortlist fitting plus training scoring, but hides this implementation difference.

| Phase | Full validation | Penalty pool / top-two pool |
|---|---|---|
| Fit all candidate models | $O(n(d+1)2^d)$ for fixed $K$ | Same |
| Compute training NLL from counts | Not required | $O(K\sum_S N_{\mathrm{obs},S})$ |
| Original coefficient-path scans | Not required | $O(g2^d)$ |
| Rank models within complexity groups | Not required | At most $O(d2^d)$ with full sorting |
| Score validation examples | $O(m(d+K)2^d)$ | $O(m\sum_{f\in P_r}(|S_f|+K))\leq O(mL(d+K))$ |
| Select the validation winner | $O(2^d)$ | $O(L)$ |
| Predict once with selected model | $O(s+K)$ | $O(s+K)$, using the selected feature count $s$ |

The earlier helper computes validation scores for every fitted candidate before screening. That eager path has no validation-evaluation speed advantage. The new runtime comparison first fits and screens using training data alone, then scores validation only for the retained candidates. The operational selectors are checked against the shared-bank selections; count-based training scoring is also checked against the old per-example formula. When training dominates, savings in validation can be small; with sufficiently small $m$, training-score and screening overhead can even make a shortlist slower. Top two generally evaluates more validation candidates than top one.

The frozen runtime matrix measures each method with a separately recomputed fit. Fitting includes sufficient-count training scoring when required; shortlist and validation selection are separate phases. Total time runs from fitting dispatch until the selected model is available, including small intervening dispatch and timer overhead. Data generation, file IO, risk diagnostics, prediction, reporting, and object teardown are excluded. Prediction is a separate batch of 2,000 calls with scalar checksum accumulation, reported per query. One warmup round is discarded; seven measured rounds use seeded randomized method order. Medians and inclusive interquartile ranges describe local variation, not statistical uncertainty about other hardware.

The worst-case dependence on $d$ remains exponential. No scalability claim follows from timing five features. With fixed five-feature banks and fixed $K$, the counting and scoring passes grow linearly in sample size, apart from constant overhead and hardware effects.

For sparse storage, a subset of size $s$ has at most $\min(n,2^s)$ observed state entries. Across all models,

```math
N_{\mathrm{states}}
\leq\sum_{s=0}^{d}{d\choose s}\min(n,2^s)
\leq\min(n2^d,3^d).
```

Counts add at most a factor of $K$. Stored projected tuple keys also consume feature slots, with bound

```math
N_{\mathrm{key\ slots}}
\leq\min\!\left(nd2^{d-1},\,2d3^{d-1}\right).
```

There is additional model metadata, container overhead, and input storage. The current implementation's dictionaries and counters are sparse, so these structural bounds are not measured byte counts. The selected model alone needs at most $\min(n,2^s)$ state entries, rather than the whole candidate bank; all methods can discard unselected models after selection. Full parameter count $2^s(K-1)$ is a statistical complexity measure, not a direct measure of allocated memory.

## 6. Claims the experiment can support

The follow-up can determine whether top two reduces the observed restriction cost enough to improve selected risk, whether it is less sensitive to the specified nuisance shift, and how much validation work and prediction cost accompany that result. It may reveal a trade-off rather than a dominant method.

Use fresh seeds for the new fixed comparisons. Keep the same fitted data and validation samples within each paired comparison. Distinguish exact distributional risk evaluation from uncertainty across finite training and validation samples. Treat intervals across the several scenarios, sample sizes, methods, and risk definitions as pointwise exploratory intervals unless a simultaneous procedure is explicitly specified. A favorable cell is not a universal advantage, and measured runtime ratios remain specific to the implementation and machine.
