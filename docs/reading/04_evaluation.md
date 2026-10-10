# Evaluation: Claims, Metrics, and Their Limits

Reading edition of the [frozen v1.1.0 source](https://github.com/Suyu210/Probabilistic-Agent-Workflow-Modeling/blob/v1.1.0/docs/04_evaluation.md). Only mathematical rendering syntax and relative links have been adapted.

## 1. Reproducible Protocol

The reference experiment generates 240 traces with seed 13. Sorting trace IDs and taking the first 70% for training gives 168 training and 72 test traces: 1,199 and 514 steps. No trace crosses the split. All seven models use the same examples and 19 labels.

The vocabulary is built from train **and** test labels. This reproduces the original closed-catalog experiment; it is not an unseen-tool evaluation. Real data should use a known tool catalog or train-only vocabulary with an explicit unknown-label policy.

Training fits count tables and macro dictionaries. The test set is used for model ranking by (macro recall, accuracy) and threshold exploration. Therefore “best model” and “best threshold” are descriptive selections on this test set, not an independent final evaluation after development-set selection.

## 2. Prediction and Probability Quality

For $n$ examples and the $K_{\rm test}$ classes with positive test support:

```math
\mathrm{Accuracy}=\frac1n\sum_i\mathbf1[\widehat a_i=a_i],
\quad
\mathrm{MacroRecall}=\frac1{K_{\rm test}}
\sum_c\frac{TP_c}{TP_c+FN_c}.
```

Macro recall gives each observed class equal weight; it does not certify rare-class reliability. Report support and per-class recall as well. Top-k accuracy uses $k=\min(3,K)$.

```math
\mathrm{NLL}=-\frac1n\sum_i\ln q_i(a_i),
\qquad
\mathrm{Brier}=\frac1n\sum_i\sum_c
\left(q_i(c)-\mathbf1[a_i=c]\right)^2.
```

NLL uses natural logs and a probability floor of $10^{-12}$. Brier is summed over classes, not divided by $K$. Both are proper probability scoring rules, not pure calibration statistics: improvement can reflect discrimination as well as calibration.

Ten confidence bins compare mean top-action probability with observed accuracy; empty bins are omitted. The generic per-tool, confusion, calibration, and single-step threshold exports refer to the test-ranked model. The all-model distributions remain in `predictions.json`.

## 3. Confidence Gates and Cost Proxies

At confidence threshold $\theta$, accepted single-step predictions form $G_\theta$:

```math
\mathrm{coverage}=|G_\theta|/n,\quad
\mathrm{gatedAccuracy}=\frac{\#\text{correct in }G_\theta}{|G_\theta|},
\quad
\mathrm{correctReuseRecall}=\frac{\#\text{correct in }G_\theta}{n}.
```

False reuse rate uses accepted predictions as denominator. Conservative macro recall counts abstentions as false negatives. The legacy CSV uses zero for accuracy/precision on an empty accepted set; statistically these conditional quantities are undefined. Public DAG figures leave empty-proposal precision unplotted.

The assumed token proxy is

```math
\mathrm{netSavings}=1200\,|G_\theta|-2400\,\#\text{wrong accepted}.
```

It is a sensitivity-model value, not measured tokens saved by an agent. A positive proxy does not establish positive deployment utility.

## 4. Workflow Metrics Must Retain Their Protocol

| Protocol | What is known when selecting a macro? | What its precision means |
|---|---|---|
| DAG forward proposal replay | Prefix and model probabilities | Exact agreement of proposed sequences with logged suffixes |
| Retrospective stable windows | Actual future states and actions | One by construction for accepted windows |
| Dictionary compression | Full logged action sequence | Exact pattern matching; no prospective precision estimate |

DAG reuse precision is correct whole-macro matches / proposals. Correct step recall is steps covered by correct matches / **all test steps**, not recall against independently annotated reusable opportunities. Net saved steps is $`(N-U)-\#\text{wrong proposals}`$, a one-unit failure penalty. Proposed-step rate can exceed one because wrong proposals can overlap and run past the recorded suffix.

Dictionary compression reports $1-U/N$, coverage, macro count, and mean matched length. Stable-window compression uses the same unit accounting but different candidate selection. In `fusion_vs_cascade_value.csv`, `delta_compression_gain` is the **dictionary** difference; `delta_utility` is the difference between best retrospective-window net-step proxies. They are not interchangeable.

## 5. Quantifying the Specific Value of Fusion

Accuracy/recall deltas are joint minus cascade. NLL/Brier improvements are cascade loss minus joint loss. Conflict gain is the accuracy difference on indices where state-only and DAG top actions disagree.

Training plug-in conditional entropies estimate:

```math
I(A;P\mid S)=H(A\mid S)-H(A\mid S,P),\quad
I(A;S\mid P)=H(A\mid P)-H(A\mid S,P).
```

They use full bounded suffix keys, not the model-selected backoff context. Finer empirical partitions tend to reduce empirical entropy even without useful generalization. Positive values do not independently prove synergy, model superiority, or an irreducible advantage over every cascade.

The distinctive value would be stronger if joint modeling improved executable coverage at a fixed failure risk, with a tuned cascade and state model as controls. No such execution result is present here.

## 6. What the Current Evidence Does Not Measure

- No held-out task family, public benchmark, multiple-seed aggregate, or confidence interval is included in the reference result.
- No genuine workflow execution, task completion, permission safety, or parameter correctness is evaluated.
- No independent subworkflow ground truth exists, so discovery precision/recall/F1 cannot yet be computed.
- No empirical training convergence, human tuning effort, CPU/GPU speedup, or latency reduction is established.

Next experiments should split by task/trace into train/dev/test, learn dictionaries on training only, tune gates on dev, and evaluate the fixed system on test. Use trajectory-level bootstrap intervals and multiple seeds; individual dependent steps are not independent replicates.

## 7. Depth, Breadth, and Dispersion

These remain useful proposed diagnostics, not current success criteria. Define depth as executed sequence length or planning horizon; breadth as distinct tool types or admissible branches; decision dispersion by action entropy or effective branching $\exp(H_{\rm nat}(A\mid Z))$. Track these at equal task difficulty and success constraints.

Fewer nodes or a tighter scatter can reflect omitted behavior or visualization layout rather than better reasoning. Compare pre/post macro planning units, actual API calls, success, failure, and costs together. Current context support/confidence scatter and matched suffix depth are descriptive, not evidence of iterative convergence.

## 8. Test Scope

The preserved suite covers state construction, count models, evaluation metrics, DAG context matching/edges/mining, joint conditioning, and a small end-to-end run. Added tests check input round trips including numeric step zero, malformed formats, trace separation, probability normalization, retrospective-window semantics, and threshold plotting behavior.

The separate reference verifier checks every published table and all per-model predictions against a freshly generated run. Reproduction establishes implementation consistency, not external scientific validity. See [commands and recorded checks](../../experiments/README.md).
