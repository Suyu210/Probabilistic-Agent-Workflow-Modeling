# From Predictive Sufficiency to Reuse Decisions

Reading edition of the [frozen v1.1.0 source](https://github.com/Suyu210/Probabilistic-Agent-Workflow-Modeling/blob/v1.1.0/docs/06_decision_sufficiency.md). Only mathematical rendering syntax and relative links have been adapted.

**Status:** explanatory derivations using standard tools. No risk-controlled executor is implemented, and no empirical workflow-success guarantee is inferred from this section.

## 1. A Counterexample

Suppose the history contains a fair binary write-permission variable $R$. The next action is always `inspect_code`. Consider a fixed macro

~~~text
inspect_code -> edit_code -> run_tests
~~~

In this constructed example, let the macro succeed exactly when $R=1$. Write its potential execution outcome as $Y^w=R$. A constant representation $Z$ discards permission but still predicts the next action perfectly:

```math
I(A;H\mid Z)=0,\qquad I(Y^w;H\mid Z)=\ln 2.
```

Therefore,

```math
A\perp H\mid Z\quad\not\Rightarrow\quad Y^w\perp H\mid Z.
```

Sufficiency must be defined relative to a target. A macro decision may need its success, cost, and termination-state distribution, not only the next action. This example identifies a possible failure mechanism; it does not prove that this mechanism caused the observed compression result.

## 2. Fix a Decision Problem Before Deriving a Bound

Fix one macro $w$, a distribution over starting histories, and a well-defined outcome law. Relative to returning to a reference planner, assign utility 0 to not reusing, benefit $B\gt 0$ to successful reuse, and loss $C\gt 0$ to failed reuse. Assume these are constants.

Let

```math
p_H(h)=\Pr(Y^w=1\mid H=h),\qquad
p_Z(z)=\Pr(Y^w=1\mid Z=z),\qquad Z=\phi(H).
```

Expected utility of reuse is $u(p)=(B+C)p-C$, so the full-information Bayes decision is

```math
d^*(h)=\mathbf1\left[p_H(h)\geq\frac{C}{B+C}\right].
```

Here a probability threshold has a direct cost interpretation. But its input is the probability of **macro success**, not the largest next-action frequency.

## 3. Separate Information Loss from Estimation Error

Suppose a fitted estimator supplies $\widehat p_Z$ and uses the same threshold to choose $\widehat d$. If the two decisions disagree, the threshold lies between $p_H$ and $\widehat p_Z$. Pointwise regret consequently satisfies

```math
\mathrm{Regret}(h)\leq(B+C)|p_H(h)-\widehat p_Z(\phi(h))|.
```

Taking expectations and applying the triangle inequality,

```math
\mathbb E[\mathrm{Regret}]
\leq(B+C)\left(
\mathbb E|p_H-p_Z|+\mathbb E|p_Z-\widehat p_Z|
\right).
```

The first term is information already lost by compression. The second is the error of estimating the compressed conditional probability.

Because $Z$ is a function of $H$,

```math
I(Y^w;H\mid Z)=
\mathbb E_H D_{\rm KL}
\left(\mathrm{Bern}(p_H)\Vert\mathrm{Bern}(p_Z)\right).
```

Bernoulli total variation equals $|p_H-p_Z|$. Pinsker's inequality with natural logarithms, followed by Jensen's inequality, yields

```math
\mathbb E|p_H-p_Z|\leq
\sqrt{\tfrac12 I(Y^w;H\mid Z)}.
```

Thus

```math
\boxed{
\mathbb E[\mathrm{Regret}]
\leq(B+C)\left[
\sqrt{\tfrac12 I(Y^w;H\mid Z)}
+\mathbb E|p_Z-\widehat p_Z|
\right].
}
```

For completeness, the needed Bernoulli Pinsker inequality follows by fixing $q\in(0,1)$ and setting
$f(p)=D_{\rm KL}(\mathrm{Bern}(p)\Vert\mathrm{Bern}(q))-2(p-q)^2$.
Then $f(q)=f'(q)=0$ and
$f''(p)=1/[p(1-p)]-4\geq0$, so convexity gives $f(p)\geq0$. Endpoints follow by limits or extended-real interpretation.

## 4. Scope of the Argument

The bound concerns one binary decision for one fixed macro with fixed utility and starting distribution. It is not a long-horizon policy-regret bound, optimal MDP solution, or bound on failure probability within a selected high-risk subgroup.

Ordinary logs do not identify outcomes of macros that were never executed. Estimating $p_H$ or $p_Z$ requires controlled execution or explicit identification and coverage assumptions. Predictive NLL for $A$ and teacher-generated stability labels cannot substitute for outcome evidence about $Y^w$.

## 5. A Testable Next Objective

A future controller $g$ chooses a macro $W$ or replans:

```math
\begin{aligned}
\max_{\phi,g}\quad &\mathbb E[\text{net planning cost saved}]\\
\text{subject to}\quad
&\Pr(Y^W=0\mid g(Z)\ne\text{replan})\leq\varepsilon,\\
&\text{task-success degradation relative to reference}\leq\delta,\\
&\mathrm{Complexity}(\phi)\leq B_0.
\end{aligned}
```

Report coverage because conditional failure risk is undefined if nothing is reused. Statistical uncertainty must be considered when validating the constraints.

Three experiments would distinguish mechanisms: vary state-prefix interaction strength at fixed sample budget; hold next-action distributions constant while changing macro success conditions; then evaluate executable reuse at matched risk and success constraints. A tuned cascade, state-only model, and outcome-aware model are necessary controls.

The conceptual connection to information bottleneck, options, and selective prediction is explained in [Related Work](../07_related_work.md). Those connections motivate the research direction; they do not establish novelty.
