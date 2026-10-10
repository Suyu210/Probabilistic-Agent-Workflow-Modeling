# State complexity and predictive risk

Reading edition of the [frozen v1.1.0 source](https://github.com/Suyu210/Probabilistic-Agent-Workflow-Modeling/blob/v1.1.0/research/state_regularization/theory.md). Only mathematical rendering syntax and relative links have been adapted.

This note studies one question: when does a finer workflow state improve action prediction enough to justify estimating more probabilities? The controlled experiments use independent episodes with one action per episode. The result below does not assume that successive steps within an actual workflow are independent, and does not establish a bound for such correlated steps.

## Setting

Let $D=\{(H_i,A_i)\}_{i=1}^{n}$ be independent, identically distributed samples, with $n\geq 1$. The history $H_i$ contains only information generated before the action label $A_i$. Fix the action alphabet $\mathcal A$, with $K$ actions, and a representation $S=\phi(H)$ with a finite state alphabet $\mathcal S$, of size $M$. Both alphabets and $\phi$ are fixed before observing $D$.

For a subset of $d$ binary history fields, the state alphabet is the full Cartesian product, so $M=2^d$, including states absent from the training sample. The empty subset has one state. The number of free conditional-probability parameters is

```math
C(\phi)=M(K-1).
```

Write $N_s=\sum_i\mathbf 1\{\phi(H_i)=s\}$ and $N_{s,a}=\sum_i\mathbf 1\{\phi(H_i)=s,A_i=a\}$. Add-one smoothing gives

```math
\widehat q_D(a\mid s)=\frac{N_{s,a}+1}{N_s+K}.
```

An unobserved state therefore receives the uniform distribution, with no fallback to a global action-frequency estimate. All logarithms below are natural. For a fresh observation independent of $D$, define the population negative log-likelihood

```math
R(\widehat q_D)=\mathbb E_{H,A}[-\log\widehat q_D(A\mid\phi(H))].
```

## A fixed-representation bound

Let $\pi_s=P(S=s)$ and $p_{s,a}=P(A=a\mid S=s)$. Conditional probabilities at states with $\pi_s=0$ may be assigned arbitrarily because they have zero weight. For the fixed representation above,

```math
\mathbb E_D[R(\widehat q_D)]-H(A\mid H)
= I(A;H\mid S)
+\mathbb E_D\!\left[\sum_s\pi_s
 D_{\mathrm{KL}}(p_s\Vert\widehat q_D(\cdot\mid s))\right],
```

and the estimation term satisfies

```math
0\leq
\mathbb E_D\!\left[\sum_s\pi_s
 D_{\mathrm{KL}}(p_s\Vert\widehat q_D(\cdot\mid s))\right]
\leq\frac{M(K-1)}{n+1}.
```

The first term measures information lost by the representation. The second measures the error in estimating its conditional action probabilities. This is an elementary bound obtained from standard inequalities; no novelty is claimed.

**Proof.** For every realized training sample, the cross-entropy identity gives

```math
R(\widehat q_D)
=H(A\mid S)+\sum_s\pi_s
 D_{\mathrm{KL}}(p_s\Vert\widehat q_D(\cdot\mid s)).
```

Since $S$ is a function of $H$, we have $H(A\mid S)-H(A\mid H)=I(A;H\mid S)$. Taking expectations proves the decomposition. Nonnegativity follows from nonnegativity of KL divergence.

To bound the estimation term, condition on $N_s=m$ for a state with positive probability, and abbreviate its action probabilities by $p_a$. Each action count has marginal distribution $N_{s,a}\sim\mathrm{Binomial}(m,p_a)$. The inequality $\log x\leq x-1$ implies

```math
D_{\mathrm{KL}}(p\Vert q)
\leq\sum_a\frac{p_a^2}{q_a}-1.
```

For $p_a\gt 0$, using $1/(j+1)=\int_0^1t^j\,dt$ and the binomial generating function gives

```math
\mathbb E\!\left[\frac{1}{N_{s,a}+1}\,\middle|\,N_s=m\right]
=\int_0^1(1-p_a+p_at)^m\,dt
=\frac{1-(1-p_a)^{m+1}}{(m+1)p_a}.
```

At $p_a=0$, the expectation is $1$, equal to the limit of the right-hand side. Terms multiplied by $p_a$ or $p_a^2$ then contribute zero; as usual, $0\log(0/q)=0$. Thus

```math
\begin{aligned}
\mathbb E[D_{\mathrm{KL}}(p_s\Vert\widehat q_D(\cdot\mid s))\mid N_s=m]
&\leq\frac{m+K}{m+1}
\sum_a p_a\bigl[1-(1-p_a)^{m+1}\bigr]-1\\
&\leq\frac{K-1}{m+1}.
\end{aligned}
```

The argument also covers $m=0$. Finally, $N_s\sim\mathrm{Binomial}(n,\pi_s)$, so the same identity yields

```math
\begin{aligned}
\mathbb E_D\!\left[\sum_s\pi_s
D_{\mathrm{KL}}(p_s\Vert\widehat q_D(\cdot\mid s))\right]
&\leq(K-1)\sum_s\pi_s\mathbb E_D\!\left[\frac1{N_s+1}\right]\\
&=\frac{K-1}{n+1}\sum_s\bigl[1-(1-\pi_s)^{n+1}\bigr]\\
&\leq\frac{M(K-1)}{n+1}.
\end{aligned}
```

When $\pi_s=0$, both its weighted expectation and its summand in the middle line are zero. This completes the proof.

## Implication for the experiment

If a refinement adds no information about the action, its approximation term is unchanged, while its parameter count increases. A refinement that retains an essential interaction can instead remove substantial approximation error. For example, with independent fair bits and an action obtained by flipping $x_1\oplus x_2$ with probability $0.1$, either bit alone leaves conditional entropy $\log 2$, whereas their pair gives binary entropy $-0.1\log0.1-0.9\log0.9$.

These observations motivate the empirical criterion

```math
\widehat\phi_c\in\arg\min_{\phi\in\Phi}
\left\{-\frac1n\sum_{i=1}^{n}
\log\widehat q_{D,\phi}(A_i\mid\phi(H_i))
+\frac{c\,C(\phi)}{n}\right\}.
```

The implementation uses $cC/n$, while the fixed-representation upper bound has denominator $n+1$. Their asymptotic scales agree; the criterion is not asserted to equal a finite-sample risk bound. Its in-sample loss is generally optimistic. In particular, the proposition applies to each representation fixed independently of the sample and does **not** imply an oracle bound for the representation selected from that sample.

The candidate subsets and coefficient grid $c\in\{0,0.1,0.3,1,3,10,30,100\}$ are fixed in advance. Training data fit the distributions and select a representation for each coefficient. Independent validation data choose the coefficient by predictive negative log-likelihood. The test sample is used only after selection is complete. Direct validation selection over the same candidate subsets provides a comparison against ordinary model selection. Add-one smoothing is shared by all methods and already provides some regularization.

The initial study compares a single-signal mechanism with an XOR mechanism, with zero or three additional irrelevant bits and training sizes $100$, $300$, and $1{,}000$. Five seeds provide an exploratory check. The empirical questions are whether unnecessary refinements hurt prediction, whether necessary interactions survive selection, and how the tradeoff changes with sample size. The theorem supplies an explanation to test, not a promise that the penalized selector will dominate its comparisons.
