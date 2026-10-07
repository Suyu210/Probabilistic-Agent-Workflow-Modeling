# PAWM: what changed when the candidate set grew?

**The original penalty-based selector remains the main method; Top-2, which retains two candidates at each visited complexity, does not yet justify replacing it.** State selection has better sample efficiency than retaining all features and can reduce validation computation. Expanding the shortlist, however, did not yield consistent gains in prediction, generalization, or sample efficiency. Exhaustive training remains exponential in feature count.

This was an independent local experiment after PAWM 1.0 was frozen. The original project, the 1.0 snapshot, and the two preceding studies were unchanged. The protocol was committed as `7527e17` before execution. Candidate counts, seeds, thresholds, and shift strength were not adjusted after observing the new results.

## 1. Algorithm change and evaluation scope

The original method forms a shortlist along the training complexity-penalty path, then selects a model using independent validation data. Top-2 changes one step: at each complexity visited by that path, it retains the two models with the lowest training loss. Validation still makes the final choice.

```math
P_1\subseteq P_2\subseteq F,\qquad
\widehat f_r=\arg\min_{f\in P_r}\widehat L_V(f).
```

Five binary features give 32 projection models. Comparators are a fixed coarse model, the full-feature model, the original penalty-based selector, Top-2, and direct validation selection across all 32 models. Methods share training data, validation data, and fitted models within each condition.

| Item | Prespecified setting |
|---|---|
| Mechanisms | Single signal; two-signal XOR interaction; both with 10% label noise |
| Training sizes | 50, 100, 300, 1,000, 3,000 |
| Validation size | Fixed at 100 |
| Repetitions | Fresh seeds 200–229; 30 per setting, 300 paired conditions |
| Original-distribution risk | Exact enumeration of 32 contexts and two action outcomes; no test-sampling error |
| Distribution shift | Probability of 1 changes from 0.5 to 0.8 for each of three nuisance features; the conditional action rule is unchanged |
| Worst-group risk | Largest conditional expected loss over the eight nuisance-feature combinations |
| Intervals | Paired-seed bootstrap, 5,000 resamples, pointwise 95% intervals without multiple-comparison correction |

These are controlled independent decisions, not real workflow trajectories. The generalization check covers a distribution shift within the same mechanism and finite support. It does not test new tools, new tasks, or multistep execution.

## 2. More candidates did not reliably improve selection

“Lower / equal / higher” compares mean risk across ten settings; lower is better.

| Top-2 compared with | Metric | Lower / equal / higher | 95% interval strictly excludes zero: better / worse |
|---|---|---:|---:|
| Original penalty selector | Original distribution | 3/1/6 | 0/3 |
| Original penalty selector | Shifted distribution | 3/1/6 | 0/2 |
| Original penalty selector | Worst group | 4/1/5 | 0/2 |
| Direct full-bank validation | Original distribution | 8/0/2 | 2/0 |
| Direct full-bank validation | Shifted distribution | 8/0/2 | 1/0 |
| Direct full-bank validation | Worst group | 8/0/2 | 3/0 |

These exploratory pointwise intervals do not combine into a claim of general superiority. Training sizes reuse seeds and prefixes, so the 300 conditions are not 300 independent repetitions.

All mean differences under the original distribution are below, in NLL nats. Negative values favor Top-2.

| Scenario | Training size | Top-2 − original [95% interval] | Top-2 − direct validation [95% interval] |
|---|---:|---:|---:|
| Single signal | 50 | +0.000727 [−0.000834, +0.002596] | −0.001985 [−0.004462, +0.000156] |
| Single signal | 100 | +0.001553 [+0.000396, +0.002930] | −0.003231 [−0.006336, −0.000920] |
| Single signal | 300 | +0.000163 [−0.000590, +0.001147] | −0.002226 [−0.003690, −0.000857] |
| Single signal | 1,000 | −0.000140 [−0.001234, +0.000547] | −0.000206 [−0.001245, +0.000943] |
| Single signal | 3,000 | −0.000237 [−0.000618, +0.000072] | +0.000231 [−0.000316, +0.000800] |
| XOR | 50 | 0 [0, 0] | −0.002550 [−0.007193, 0] |
| XOR | 100 | +0.000908 [0, +0.002335] | −0.000673 [−0.002690, +0.000535] |
| XOR | 300 | +0.002099 [+0.000184, +0.004353] | −0.000529 [−0.002525, +0.001332] |
| XOR | 1,000 | +0.000355 [+0.000033, +0.000823] | −0.000237 [−0.001056, +0.000665] |
| XOR | 3,000 | −0.000064 [−0.000292, +0.000162] | +0.000072 [−0.000384, +0.000571] |

![Paired risk differences](expansion_study/figures/paired_risk_differences.png)

A simple decomposition explains the result. Let $A_r$ be the cost of excluding the full bank's best candidate, and $E_r$ the cost of validation failing to select the best retained candidate. Then

```math
R(\widehat f_2)-R(\widehat f_1)
=(A_2-A_1)+(E_2-E_1),\qquad A_2\leq A_1.
```

Set inclusion makes the first term nonpositive but does not determine the sign of the second. Across 300 conditions, Top-2 reduced restriction cost only **2 times**, and neither case changed the final model: validation did not select the newly available good candidate. In the other conditions, no newly retained candidate improved the shortlist's best population risk.

The two cases are XOR with training size 300 and seed 220, where restriction cost falls by 0.003514, and single signal with training size 50 and seed 215, where it falls by 0.005984. Final-risk improvement is 0 in both. Top-2 changes the selected features 50 times: original-distribution risk improves 14 times and worsens 36 times, with the other 250 unchanged. **Limited-validation selection error is the main constraint exposed here; adding candidates did not resolve it.**

## 3. Generalization and sample efficiency: retaining useful information

At training size 100, the three risks below are means over 30 repetitions.

| Scenario | Method | Original distribution | Shifted distribution | Worst group |
|---|---|---:|---:|---:|
| Single signal | Full features | 0.44385 | 0.45103 | 0.56308 |
| Single signal | Original penalty selector | 0.33750 | 0.33927 | 0.34319 |
| Single signal | Top-2 | 0.33906 | 0.34042 | 0.34541 |
| Single signal | Direct full-bank validation | 0.34229 | 0.34333 | 0.35505 |
| XOR | Full features | 0.44377 | 0.43823 | 0.56197 |
| XOR | Original penalty selector | 0.34305 | 0.34340 | 0.34374 |
| XOR | Top-2 | 0.34395 | 0.34389 | 0.34553 |
| XOR | Direct full-bank validation | 0.34463 | 0.34401 | 0.34952 |

Selected models retain lower risk than the full-feature model under this controlled shift. Direct validation has a similar advantage, so the entire gain cannot be attributed to the complexity penalty. Top-2 establishes no consistent advantage over the original method. A shift need not increase risk: reweighting can emphasize contexts whose probabilities happened to be estimated more accurately.

A distribution-shift bound is available directly for this experiment. Let $P$ be the original distribution, $Q$ the shifted distribution, and $R^*=h(0.1)=0.3250829734$ the optimal risk. Every fitted model satisfies:

```math
R_Q(f)-R^*\leq4.096\,[R_P(f)-R^*].
```

The density ratio is at most $(0.8/0.5)^3$, and the excess log loss in each context is a nonnegative KL divergence. A model that ignores the three nuisance features has exactly unchanged risk under this particular shift. See the [theory](expansion_theory.md).

Count models fit in one pass; they have no iterative optimization convergence count. Statistical convergence is therefore described by a prespecified sample-efficiency measure: the first tested training size at which mean original-distribution excess NLL is at most 0.01 and remains so at every larger tested size.

| Method | Single signal | XOR interaction |
|---|---:|---:|
| Fixed coarse model: first signal only | 100 | Not reached by 3,000 |
| Full features | 3,000 | 3,000 |
| Original penalty selector | 300 | 1,000 |
| Top-2 | 300 | 1,000 |
| Direct full-bank validation | 300 | 1,000 |

On the tested grid, the selectors reach the threshold with 1/10 and 1/3 of the full-feature model's training data. The three selectors do not differ on this measure. The fixed coarse model is most sample-efficient for the single-signal mechanism because it happens to know the sufficient feature in advance. The same fixed choice loses the necessary interaction under XOR and misses the target. The goal is to retain sufficient information while suppressing unnecessary refinement.

This is a descriptive finite-grid result, not an exact sample-complexity bound or asymptotic convergence rate. Validation size stays at 100; more training data alone cannot guarantee that selection error vanishes.

![Learning curves and distribution shift](expansion_study/figures/learning_and_shift.png)

Prediction and structural recovery also differ. All three selectors retain the necessary features in all 300 conditions, but often include nuisance features at larger training sizes. At training size 3,000, the original method's mean parameter counts are 12.67 for single signal and 13.20 for XOR, well above the minimal sufficient counts of 2 and 4. Top-2 gives 11.53 and 13.60; in both settings its mean risk and complexity exceed direct validation. **Lower prediction error does not imply recovery of the simplest structure.**

## 4. Runtime and complexity: less validation work, the same training bottleneck

Timing was run separately to exclude exact-risk evaluation and experiment-recording overhead. Seven size settings were measured, with one warm-up and seven measured repetitions per method, in randomized order within each round: 245 formal timing records. Every method fits independently. Fixed coarse and fine methods fit one model; direct validation skips unnecessary training-loss calculation; shortlist methods compute validation loss only for retained candidates.

With training size 1,000 and five features, the following times cover fitting through final model selection, in milliseconds. Brackets show interquartile intervals across seven local repetitions, not confidence intervals.

| Method | Validation size 100 | Validation size 1,000 |
|---|---:|---:|
| Fixed coarse model | 1.15 [1.11, 1.33] | 1.21 [1.20, 1.49] |
| Single full-feature model | 1.65 [1.52, 1.70] | 2.20 [1.80, 2.31] |
| Original penalty selector | 50.27 [48.05, 50.73] | 56.17 [52.92, 66.85] |
| Top-2 | 47.84 [45.32, 48.88] | 58.97 [58.26, 65.41] |
| Direct full-bank validation | 55.14 [53.57, 55.97] | 135.99 [120.87, 143.21] |

At validation size 1,000, median total time is approximately **58.7%** lower for the original method and **56.6%** lower for Top-2 than for direct validation. Their shortlists require validation of 3 and 5 models, respectively, versus 32. Savings are smaller at validation size 100 because all three methods still train the full bank. Top-2's slightly lower total time in that row is a local timing observation, not evidence of a faster algorithm: its validation stage does more work, while fitting times vary with system conditions.

Fixed models train fastest but do not perform automatic representation selection; the coarse model also lacks necessary XOR information. Prediction takes microseconds across all methods, with no consistent Top-2 latency advantage. For training size 1,000, validation size 100, and five features, the original method, Top-2, and direct validation take approximately 1.81, 1.98, and 2.18 microseconds per prediction. Their ordering changes at validation size 1,000. Algorithm structure is a more reliable guide to cost than small local timing differences.

![Runtime comparison](expansion_study/figures/runtime_tradeoffs.png)

Let $n$ be training size, $m$ validation size, $d$ the number of binary features, $K$ the action count, $L$ the shortlist size, and $s$ the selected feature count.

| Stage | Complexity and finding |
|---|---|
| Training all projections | $O(n(d+1)2^d)$ for fixed $K$; paid by all three automatic selectors |
| Full-bank validation | $O(m(d+K)2^d)$ |
| Shortlist validation | At most $O(mL(d+K))$; observed $L=2$–6 for the original method and 3–10 for Top-2 |
| Training loss | Summed directly from sufficient counts, at most $O(K\min(n2^d,3^d))$; skipped by direct validation |
| One prediction | $O(s+K)$; a smaller final state can reduce constant costs |
| Bank state storage | At most $\min(n2^d,3^d)$ state entries, plus counts, keys, and container overhead |

Five-feature experiments do not establish large-scale scalability. Training and bank storage remain exponential in feature count. This study neither reduces peak-memory order nor measures actual memory bytes; parameter counts and observed-state counts are structural measures. After selection, any method can deploy only its final model.

## 5. Research decision and supporting records

The result sharpens the question: how can limited validation data reliably select a representation that retains sufficient information without excessive refinement? The work now connects fixed-representation information loss and estimation error with the restriction cost and validation-selection error of model selection. Controlled counterexamples, learning curves, and computational costs expose the tradeoffs.

Top-2 was retained as an ablation with its negative results, rather than adopted as the default algorithm. The next priority was to understand **why predictive risk and minimal sufficient structure recovery separate**, especially when penalty scaling changes with training size while validation size remains fixed. The plan was to analyze a simplified model before deciding whether another small experiment was needed. This stage did not continue tuning candidate counts or expanding experiments to seek favorable results.

Supporting records:

- [Frozen protocol](expansion_protocol.json) and [theory](expansion_theory.md).
- [All means and standard deviations](expansion_study/summary.csv), [setting-level differences and intervals](expansion_study/comparison.csv), [run-level risk decompositions](expansion_study/diagnostics.csv), and [sample efficiency](expansion_study/sample_efficiency.csv).
- [Raw timings](expansion_runtime/runtime_raw.csv) and [timing summaries](expansion_runtime/runtime_summary.csv).
- [Statistical metadata](expansion_study/metadata.json) record UTF-8/LF-normalized source hashes; [timing metadata](expansion_runtime/metadata.json) record raw-byte hashes and the local environment. Both hash sets were checked under their respective conventions.

All 120 tests passed. The data audit checked record counts, unique keys, means, paired differences, risk decompositions, the shift bound, and protocol/source consistency. Three figures are available in PNG and PDF. At this stage, results, code, and documents remained on the local research branch and had not been submitted to GitHub.
