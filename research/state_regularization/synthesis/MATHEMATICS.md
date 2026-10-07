# Regularization under finite evidence

PAWM represents a workflow decision through a pre-action history $H$, a state $S=\phi(H)$, and a next action $A$. More detailed histories permit more distinctions, a larger model family permits more choices, and sharper probabilities express stronger confidence. Each requires evidence. The organizing question is how to keep these three forms of freedom proportionate to a finite sample.

The state-selection algorithm addresses the first two together. Its complexity penalty controls which distinctions survive in a representation, while its training-selected shortlist controls which models compete on validation. These are two statistical views of the same procedure. A separate confidence layer then adjusts how strongly the selected probabilities should be trusted under a specified input perturbation.

The resulting method is sequential: select a finite state representation, freeze it, and calibrate one confidence parameter. Each stage retains its own empirical objective. Information loss, estimation error, validation selection, and channel attenuation explain why the controls are useful and what they change. The controlled experiments use independent decisions, one per episode, making these relations directly testable.

## 1. State abstraction separates information loss from estimation error

Let the action alphabet have $K$ elements. Fix a representation with $M$ possible states before drawing $n$ independent, identically distributed training pairs $D=\{(H_i,A_i)\}_{i=1}^n$. Counts and add-one estimates are

```math
N_s=\sum_i\mathbf1\{\phi(H_i)=s\},\qquad
N_{s,a}=\sum_i\mathbf1\{\phi(H_i)=s,A_i=a\},\qquad
\widehat q_D(a\mid s)=\frac{N_{s,a}+1}{N_s+K}.
```

Unobserved states receive uniform probabilities. The full conditional parameter count is $\mathcal C(\phi)=M(K-1)$, including states absent from the sample. A subset of $s$ binary fields has $M=2^s$ states.

Write $\pi_s=\Pr(S=s)$ and $p_s(a)=\Pr(A=a\mid S=s)$. For a fresh independent decision from the same law, define $R(q)=\mathbb E[-\log q(A\mid S)]$. Cross-entropy gives the exact decomposition

```math
\mathbb E_D R(\widehat q_D)-H(A\mid H)
=I(A;H\mid S)
+\mathbb E_D\sum_s\pi_s
D_{\mathrm{KL}}\!\left(p_s\,\|\,\widehat q_D(\cdot\mid s)\right).
```

**Proof.** For each fitted distribution, $R(q)=H(A\mid S)+\sum_s\pi_sD_{\mathrm{KL}}(p_s\Vert q_s)$. Since $S$ is a function of $H$, subtracting $H(A\mid H)$ produces $I(A;H\mid S)$. Taking training-sample expectations gives the displayed identity.

The first term measures predictive information discarded by compression. The second measures conditional-probability estimation error. For this fixed representation, the latter has the elementary bound

```math
0\leq\mathbb E_D\sum_s\pi_sD_{\mathrm{KL}}(p_s\|\widehat q_{D,s})
\leq\frac{M(K-1)}{n+1}.
```

**Proof.** Conditional on $N_s=m$, an action count $X$ is binomial with probability $p$. Integrating its generating function gives

```math
\mathbb E\frac1{X+1}
=\int_0^1(1-p+pt)^m\,dt
=\frac{1-(1-p)^{m+1}}{(m+1)p}.
```

Zero-probability terms are interpreted by continuity. Using $\log x\leq x-1$,

```math
\begin{aligned}
D_{\mathrm{KL}}(p\|q)&\leq\sum_a p_a^2/q_a-1,\\
\mathbb E[D_{\mathrm{KL}}(p_s\|\widehat q_{D,s})\mid N_s=m]
&\leq\frac{m+K}{m+1}\sum_a p_a[1-(1-p_a)^{m+1}]-1\\
&\leq\frac{K-1}{m+1}.
\end{aligned}
```

Apply the same reciprocal identity to $N_s\sim\mathrm{Binomial}(n,\pi_s)$ and sum:

```math
\mathbb E_D\sum_s\pi_sD_{\mathrm{KL}}(p_s\|\widehat q_{D,s})
\leq\frac{K-1}{n+1}\sum_s[1-(1-\pi_s)^{n+1}]
\leq\frac{M(K-1)}{n+1}.
```

This explains the basic trade-off. Irrelevant refinements leave the information-loss term unchanged while increasing the estimation bound. Necessary interactions can do the opposite: for independent fair bits and a noisy XOR action, either bit alone leaves entropy $\log2$, while retaining both gives binary entropy $h(e)=-e\log e-(1-e)\log(1-e)$. Effective regularization must preserve that joint information.

## 2. Selecting a representation introduces another source of error

Regularizing a representation changes both the model eventually fitted and the choice offered to validation. A broad choice can preserve useful alternatives, but it also gives finite validation data more opportunities to favor an accidental winner. The same state-selection procedure therefore needs a second analysis at the level of candidate selection.

The state selector fits a predetermined bank $F$ and, for each fixed coefficient $c$, minimizes

```math
\widehat L_D(f)+c\,\mathcal C(f)/n.
```

Independent validation selects among the distinct coefficient-path winners. The criterion is motivated by the fixed-representation bound's complexity scale. It uses optimistic training loss and a fitted representation, so the preceding theorem does not itself provide a bound for this selector. Direct validation over the same fitted bank is the comparison that isolates what training-based screening adds.

Condition on the training data. For a training-determined shortlist $\mathcal P\subseteq F$, let $\widehat f_{\mathcal P}$ and $\widehat f_F$ minimize validation loss in their respective pools. Define

```math
\begin{aligned}
A_{\mathcal P}&=\min_{f\in\mathcal P}R(f)-\min_{f\in F}R(f),\\
E_{\mathcal P}&=R(\widehat f_{\mathcal P})-\min_{f\in\mathcal P}R(f),\\
E_F&=R(\widehat f_F)-\min_{f\in F}R(f).
\end{aligned}
```

Adding and subtracting the two oracle minima proves

```math
R(\widehat f_{\mathcal P})-R(\widehat f_F)
=A_{\mathcal P}+E_{\mathcal P}-E_F.
```

Screening trades the cost of excluding useful candidates against validation selection error. The add-one probabilities satisfy $q(a\mid s)\geq1/(n+K)$, so log loss is bounded by $B=\log(n+K)$. For a pool of $L$ fitted models and $m$ independent validation observations from that population, Hoeffding's inequality and a union bound give

```math
\Pr\!\left(\sup_{f\in\mathcal P}|\widehat R_V(f)-R(f)|
\leq B\sqrt{\frac{\log(2L/\delta)}{2m}}\,\middle|\,D\right)
\geq1-\delta.
```

On this event, inserting the validation minimizer between the empirical losses of itself and the pool oracle bounds $E_{\mathcal P}$ by twice the displayed deviation. Smaller pools tighten this selection bound while possibly increasing $A_{\mathcal P}$.

The top-two experiment addressed the exclusion cost: at each complexity visited by the original penalty path, retain the two training-loss leaders. Then $\mathcal P_1\subseteq\mathcal P_2\subseteq F$ and $A_2\leq A_1$, but

```math
R(\widehat f_2)-R(\widehat f_1)
=(A_2-A_1)+(E_2-E_1).
```

The second term explains why adding candidates can worsen prediction despite improving the oracle pool. Controlling the choice space is therefore part of regularizing state selection, with its own cost when useful alternatives are excluded. The next step holds the selected information fixed and studies a different freedom: the strength of the probabilities assigned to it.

## 3. Freeze the state, then solve a convex confidence problem

A representation can retain the right information while expressing too much certainty when that information is disturbed. Confidence regularization acts directly on this remaining degree of freedom. For the selected base predictor $q$, introduce one shared scalar:

```math
q_\lambda(a\mid s)=(1-\lambda)q(a\mid s)+\lambda/K,
\qquad 0\leq\lambda\leq1.
```

Cache correct-label probabilities $p_j$ and normalized nonnegative weights $w_j$ from clean or augmented validation examples. With $d_j=1/K-p_j$,

```math
\begin{aligned}
L(\lambda)&=-\sum_jw_j\log(p_j+\lambda d_j),\\
L'(\lambda)&=-\sum_jw_j\frac{d_j}{p_j+\lambda d_j},\\
L''(\lambda)&=\sum_jw_j\frac{d_j^2}{(p_j+\lambda d_j)^2}\geq0.
\end{aligned}
```

Positive base probabilities make the derivatives finite. Endpoint derivatives identify boundary optima; otherwise monotonicity of $L'$ brackets its unique zero. Bisection reduces bracket width to $2^{-t}$ after $t$ iterations, so 20 iterations achieve width $10^{-6}$. A flat objective selects zero.

Two properties explain the correction. First,

```math
q_\lambda(a\mid s)-q_\lambda(b\mid s)
=(1-\lambda)[q(a\mid s)-q(b\mid s)].
```

Thus every action ranking is preserved for $\lambda\lt1$; at one all actions tie. Second, for positive shrinkage $q_\lambda\geq\lambda/K$, so any individual log loss is at most $\log(K/\lambda)$. Confidence can become less brittle without changing the predicted action. The next question is how much contraction the anticipated loss of input information calls for.

## 4. The trade-off has both an optimization and a channel interpretation

The confidence objective makes the exchange explicit: retain useful precision on clean inputs while reducing the cost of trusting perturbed inputs too strongly. This supplies an empirical choice of strength; a channel model gives that strength a probabilistic interpretation.

Let $C(\lambda)$ and $P(\lambda)$ be clean and perturbed validation losses for a fixed perturbation distribution. Choose

```math
\lambda_\beta\in\arg\min_{[0,1]}\{(1-\beta)C(\lambda)+\beta P(\lambda)\}.
```

For $\beta_1\lt\beta_2$, the two optimality inequalities imply

```math
(1-\beta_1)\Delta C+\beta_1\Delta P\geq0,
\qquad (1-\beta_2)\Delta C+\beta_2\Delta P\leq0,
```

and hence $\Delta C\geq0$, $\Delta P\leq0$. The empirical path orders clean cost and perturbed benefit for arbitrary fixed channels and action counts. At a moving interior optimum,

```math
\frac{d\lambda_\beta}{d\beta}
=\frac{C'-P'}{(1-\beta)C''+\beta P''},
\qquad
\frac{dP}{dC}=-\frac{1-\beta}{\beta}.
```

The confidence parameter moves toward the perturbed-loss minimizer; its direction depends on where that minimizer lies relative to the clean optimum. The slope gives a direct marginal exchange rate between the two losses.

A more specific relation follows from symmetric noise. Let $\delta$ be the probability that the perturbation channel changes the underlying binary rule and define effective exposure $u=\beta\delta$. With intrinsic error $e\lt1/2$, the perturbed mixture has error $e_u=e+(1-2e)u$. A matched clean predictor after shrinkage has error $e+(1/2-e)\lambda$. Equating them gives

```math
\lambda^*=2u,\qquad 0\leq u\leq1/2.
```

The intrinsic-error factor cancels. For independent input-bit flips, $\delta=\rho$ for a single signal and $\delta=2\rho(1-\rho)$ for XOR. Under uniform inputs and a fixed one of these rules, equal exposure gives equal population distributions of observed context and action across channel settings. This distributional equality holds for any fixed predictor; the closed-form optimum additionally uses a matched clean base.

The same identity is spectral. With $\Pi_K=\mathbf1\mathbf1^\top/K$, a symmetric $K$-action confusion channel is

```math
T_u=(1-u)I+\frac{u}{K-1}(\mathbf1\mathbf1^\top-I)
=\left(1-\frac{K}{K-1}u\right)I+\frac{K}{K-1}u\Pi_K.
```

It leaves the uniform mode unchanged and attenuates all contrast modes equally. Matching confidence shrinkage yields $\lambda^*=Ku/(K-1)$ when $u\leq(K-1)/K$. Asymmetric or heterogeneous channels can have distinct attenuation modes; the general convex trade-off remains valid, while one scalar may no longer match the channel exactly.

Design preference and actual environment frequency are separate. If the actual perturbed-environment fraction is $\gamma$, define $e_\gamma=e+(1-2e)\gamma\delta$. For the ideal binary model,

```math
R_\gamma(\beta)
=\mathrm{CE}(e_\gamma,e_\beta)
=h(e_\gamma)+D_{\mathrm{KL}}\!\left(\mathrm{Bern}(e_\gamma)\|\mathrm{Bern}(e_\beta)\right).
```

Here $\mathrm{CE}(p,t)=-p\log t-(1-p)\log(1-t)$. The shared-predictor Bayes floor is $h(e_\gamma)$ because environment identity is unobserved and the channels have the same input marginal. The smaller weighted entropy $(1-\gamma)h(e)+\gamma h(e+(1-2e)\delta)$ belongs to a predictor informed of that identity. Using the shared floor makes the cost of a mismatched operating point exactly a KL divergence.

## 5. The complete procedure and its cost

The complete method connects representation resolution, candidate competition, and confidence through two sequential algorithmic stages. The penalty-path stage selects the state and limits its validation search; the added scalar stage adjusts the selected predictor. Model construction, empirical selection, and final evaluation remain in a fixed order:

```text
Input: independent training D and validation V; fixed state family Phi;
       fixed penalty grid G, perturbation channel, confidence weights B;
       a prespecified operating-point rule.

1. Fit add-one action counts for every state representation in Phi.
2. From training loss + c * parameter_count / n, form the path over c in G.
3. Select its lowest-validation-loss model; freeze its representation and counts.
4. Cache correct-label probabilities for V and the fixed perturbation masks.
5. For each beta in B, solve the convex weighted confidence objective.
6. Use the prespecified beta, analytically mapped exposure, or empirical budget rule.
7. Return the selected representation and its one-scalar confidence correction.
   Evaluate on the held-out distribution only after all choices are fixed.
```

The budget rule selects the largest fixed-grid weight whose clean validation loss is within the stated allowance of the clean-calibrated point. Empirical Pareto ordering makes feasible points a prefix. The same validation records are reused sequentially in state and confidence selection; the finite-class bound in Section 2 concerns the base pool and does not by itself cover this final data-dependent confidence fit. Final performance is assessed after the complete selector is frozen.

For $d$ binary candidate fields and fixed $K$, fitting all subsets costs $O(n(d+1)2^d)$. Training loss is computed from sufficient counts; direct validation skips this extra score. Validating a shortlist of $L$ models costs at most $O(mL(d+K))$, compared with $O(m(d+K)2^d)$ for the full bank. The subset search retains its exponential dependence on $d$.

For the two-bit augmentation, four predictions per validation record serve every confidence weight. A six-weight path therefore uses $4m$ cache predictions rather than $21m$ when rebuilding each cache. With $B$ weights, scalar solving still costs $O(Bm\log(1/\varepsilon))$. Deploying the chosen predictor adds one scalar and $O(K)$ arithmetic to its $O(s+K)$ prediction cost.

Finally, sparse candidate storage has at most $\min(n2^d,3^d)$ observed state entries, since $\sum_{S\subseteq[d]}\min(n,2^{|S|})$ is bounded by both quantities. Counts, tuple keys, and container overhead are additional. The computational gain comes from screening validation candidates and reusing confidence predictions; state-search complexity is unchanged.
