# Formulation: What Information Does a Decision Need?

## 1. From Traces to Random Variables

Let a trajectory be $\tau_i=(e_{i,0},\ldots,e_{i,T_i-1})$. Before action $t$, let $H_t$ contain the observable history and current known context. Let $A_t$ be the normalized tool type executed at that position.

Fix the behavior policy $\mu$ that generated the logs. The supervised target is

$$
p_\mu(a\mid h)=\Pr_\mu(A_t=a\mid H_t=h).
$$

This predicts logged behavior; it does not establish that the behavior is optimal. A different policy, task distribution, or tool catalog may change the conditional law.

The implementation constructs $S_t=\phi(H_t)$:

$$
S_t=(\text{task},\text{phase},\text{previous tool},
\text{previous error},\text{evidence},\text{budget bucket}).
$$

History excludes the current target action. The error flag uses the previous event's status. Evidence and phase must be available **before** the target action; a real-data adapter must not derive phase from the target tool after the fact. Budget buckets are high for $b\geq .66$, medium for $.33\leq b<.66$, low for $0<b<.33$, and depleted otherwise.

The workflow coordinate is

$$
P_t=\psi(H_t)=(\text{task type},\operatorname{suffix}_{\leq d}(A_{<t})),
\qquad d=4.
$$

The joint coordinate $Z_t=(S_t,P_t)$ combines situation and recent order.

~~~mermaid
flowchart TD
  A["Reduce repeated planning, subject to reliability"] --> B["Predict logged next action"]
  A --> C["Identify reusable fragments"]
  H["Pre-action history H"] --> S["State S: situation"]
  H --> P["Context P: action order"]
  S --> Z["Joint coordinate Z = (S,P)"]
  P --> Z
  Z --> B
  B --> Q["Counts, smoothing, probability quality"]
  Q --> C
  C --> D["Offline matching and compression"]
  D --> E["Missing evidence: execution outcomes and costs"]
~~~

The arrow from prediction to candidate discovery is implemented. The arrow from discovery to **reliable execution** remains a research question.

## 2. A State Is a Partition of Histories

Two histories with the same state share an estimated action distribution. Coarse partitions pool evidence but may mix different decisions. Fine partitions preserve distinctions but leave sparse counts.

For positive-probability histories, define predictive equivalence by

$$
h\sim_A h'
\iff p(A=\cdot\mid H=h)=p(A=\cdot\mid H=h').
$$

A representation is sufficient for this target if $A\perp H\mid Z$. This is predictive sufficiency for $A$, not Fisher-Neyman sufficiency for an unknown parameter, and not a proof that $Z$ is a Markov environment state.

The joint representation is the common refinement of the state and prefix partitions:

$$
\sigma(S)\subseteq\sigma(S,P),\qquad
\sigma(P)\subseteq\sigma(S,P)\subseteq\sigma(H).
$$

It can distinguish every event distinguishable by either coordinate. Whether the extra distinctions can be estimated reliably is a separate issue.

## 3. The Matrix and the Graph Are Different Objects

The state-action matrix is

$$
M_{s,a}=q(a\mid s),\quad M_{s,a}\geq0,\quad \sum_aM_{s,a}=1.
$$

It is generally rectangular. It is not the controlled environment dynamics
$T(s'\mid s,a)$. The historical model name `state_markov` does not change that distinction.

The DAG uses nodes $(\text{task},u)$, where $u$ is a bounded action sequence, and edges

$$
(\text{task},u)\longrightarrow(\text{task},u\mathbin{\|}a).
$$

Edges increase sequence length, so this expansion graph is acyclic. Prediction slides over suffixes of the actual history, which can include repeated actions. There is no contradiction between an acyclic context graph and a looping agent trajectory.

The empty sequence is a **task prior**, aggregated across positions, not exclusively a start node. Exported edge probabilities are raw count ratios; predictive distributions use smoothing. This is a bounded sequence-context model, not general dependency-DAG induction.

## 4. Probability Estimation

For any context $c$ and $K$ action labels,

$$
q(a\mid c)=\frac{N(c,a)+\alpha}{N(c)+\alpha K}.
$$

For $\alpha>0$, this is the posterior predictive under a symmetric Dirichlet prior. It avoids zero probabilities but can flatten small-sample contexts. Maximum probability
$\max_a q(a\mid c)$ is confidence; entropy
$-\sum_a q(a\mid c)\log_2q(a\mid c)$ measures concentration. Neither is independently a workflow-success probability.

The joint estimator interpolates four normalized distributions:

$$
q_U(a\mid s,p)=\lambda_Jq_J(a\mid s,p)+\lambda_Sq_S(a\mid s)
+\lambda_Pq_P(a\mid p)+\lambda_0q_0(a).
$$

Weights are nonnegative and sum to one. Actual weights and backoff rules are given in [Methods](03_methods.md); they are fixed, not learned.

## 5. Why More Information May Not Improve the Fitted Model

At the true distribution, the best expected log loss given $X$ equals
$\mathrm H(A\mid X)$. Hence

$$
\mathrm H(A\mid S)-\mathrm H(A\mid S,P)=I(A;P\mid S)\geq0.
$$

For a fixed trained estimator, evaluated on the same population, define

$$
\mathcal E_X=\mathbb E_X D_{\mathrm{KL}}
\big(p(\cdot\mid X)\Vert q_X(\cdot\mid X)\big).
$$

Adding and subtracting $\ln p(A\mid X)$ gives

$$
\mathcal L_X=\mathrm H(A\mid X)+\mathcal E_X,
\qquad
\boxed{\mathcal L_{SP}-\mathcal L_S
=-I(A;P\mid S)+\mathcal E_{SP}-\mathcal E_S.}
$$

Information gain competes with estimation and approximation error, including the bias introduced by smoothing and fixed interpolation. Joint conditioning improves fitted NLL only if the first benefit exceeds the added error.

These are standard identities, applied retrospectively to interpret the prototype. All terms here use natural logarithms. The diagnostic CSV reports training-set plug-in entropies in **bits**; multiply by $\ln 2$ to convert units, but do not substitute training entropy estimates into a population identity alongside test losses and call it a verified decomposition.

## 6. Why Output-Level Fusion Can Lose Interactions

The implemented cascade sees $R=(q_S(\cdot\mid S),q_P(\cdot\mid P))$. For fixed fitted models, $R$ is a function of $(S,P)$, so it may discard distinctions.

For example, let independent fair bits $S,P$ determine $A=S\oplus P$. Either marginal predictor returns $(1/2,1/2)$ in all cases, while the joint pair determines $A$. An output-only rule cannot recover this interaction.

This is an explanatory counterexample, not an empirical description of the synthetic corpus. A cascade given raw coordinates and a learned interaction model need not have this limitation. The experiment compares one specified cascade, not all possible cascades.

The next step in the argument is [whether a representation sufficient for $A$ is sufficient for workflow outcomes](06_decision_sufficiency.md).
