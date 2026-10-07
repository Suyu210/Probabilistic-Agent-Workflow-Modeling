# PAWM: what does regularization improve?

**The most consistent result is a smaller average model. Predictive gains are small and depend on the setting; this study does not establish general superiority over direct validation selection.** It decomposes the differences into measurable quantities and identifies a specific failure mechanism for further study.

## Study design

On 2026-10-06, the [supplementary protocol](validation_protocol.json) was fixed in local commit `9a51024` before the experiment ran. The algorithm, candidates, smoothing, and penalty coefficients remained unchanged; parameters were not adjusted in response to results.

- Two known mechanisms: a single signal and a two-signal XOR. All five inputs are generated before the action label.
- Training sizes of 100 and 1,000; validation sizes of 20, 100, and 500; 30 fresh seeds (100–129) per setting.
- A total of 12 settings and 360 paired conditions. Training and validation prefixes are shared across settings, so these are not 360 independent repetitions.
- Model choices are frozen before enumerating all 32 inputs and weighting by the true action probabilities to calculate **exact population NLL**. This removes test-sampling error; training and validation randomness remain.
- Population risk never selects models or tunes parameters. The best fitted candidate under population risk is used only for retrospective decomposition.

This change was necessary in practice. In the earlier pilot, the finite test set ranked regularization slightly worse for the single-signal mechanism with 1,000 training samples and seed 2: a difference of +0.000298. Exact population risk ranked it slightly better: −0.000235. A small difference cannot be judged reliably from one finite test set.

## Main results

The table reports mean population-NLL differences, **regularized minus direct validation selection**, in nats. Negative values favor regularization.

| Mechanism | Training size | Validation size 20 | Validation size 100 | Validation size 500 |
|---|---:|---:|---:|---:|
| Single signal | 100 | −0.006561 | −0.004585 | −0.000313 |
| Single signal | 1,000 | −0.000476 | −0.000628 | −0.001010 |
| XOR | 100 | −0.002286 | −0.003426 | −0.000018 |
| XOR | 1,000 | −0.000472 | +0.000017 | −0.000274 |

The mean favors regularization in 11 settings, but only 4 pointwise 95% bootstrap intervals lie entirely below zero; the remaining 8 cross zero. Each interval uses 30 paired seeds and 5,000 resamples within its setting. **There is no multiple-comparison correction.** The count “11/12” is not an independent significance test. Full intervals are in [comparison.csv](validation_study/comparison.csv).

The mean parameter count is smaller in all 12 settings, although not necessarily in every repetition. Both selectors retain the necessary signals in every condition of this study; they differ mainly in how much nuisance information they keep.

For the single-signal mechanism with 100 training and 20 validation samples:

| Method | Mean population NLL | Mean parameter count |
|---|---:|---:|
| Regularized selection | 0.343623 | 3.33 |
| Direct validation selection | 0.350184 | 6.07 |

The risk-difference interval is [−0.011169, −0.002593]. Candidate restriction helps under this controlled condition, with a gain of approximately 0.00656 NLL. This is not an equivalent numerical increase in accuracy.

![Population-risk differences and pointwise intervals](validation_study/figures/validation_risk_difference.png)

**The study also does not establish that smaller validation sets always make regularization more useful.** For XOR with 100 training samples, the largest mean gain occurs with 100 validation samples. For the single-signal mechanism with 1,000 training samples, it occurs with 500. Both training-estimation error and validation-selection error matter.

## Mathematical interpretation

The regularized method first uses training data to reduce 32 candidates to a small shortlist, then lets validation select within that shortlist. The theoretical maximum is 6 candidates. This study produces 2–5, with setting-level means of approximately 2.8–3.7.

Let $F$ be the full fitted bank, $P$ the candidates on the penalty path, and $R$ population risk. The selected-risk difference has the exact decomposition:

```math
\begin{aligned}
R(\widehat f_P)-R(\widehat f_F)
&=\underbrace{\min_{P}R-\min_{F}R}_{A:\text{ restriction cost}}\\
&\quad+\underbrace{R(\widehat f_P)-\min_{P}R}_{E_P:\text{ shortlist selection error}}\\
&\quad-\underbrace{R(\widehat f_F)-\min_{F}R}_{E_F:\text{ full-bank selection error}}.
\end{aligned}
```

Regularization improves risk only when the reduction in selection error, $E_F-E_P$, exceeds the restriction cost $A$. The derivation and a finite-candidate validation-error bound appear in [selection_theory.md](selection_theory.md). This is standard finite-class analysis, not a new universal-superiority theorem.

For the single-signal setting with 100 training and 20 validation samples:

```math
D=0.000455+0.008433-0.015449=-0.006561.
```

Restricting candidates incurs a small cost but reduces selection error by more, lowering population risk. The decomposition was numerically checked in all 360 conditions. [Individual diagnostics](validation_study/diagnostics.csv) retain every term.

![Three components of the risk difference](validation_study/figures/selection_gap_decomposition.png)

## Two informative counterexamples

**Excluding a good candidate can incur a real cost.** For the single-signal mechanism with 100 training samples, 500 validation samples, and seed 100, regularization selects a 2-parameter model with population risk 0.335931; direct validation selects a 4-parameter model with risk 0.332820. Both methods select the population-best fitted model within their respective candidate sets. The difference, 0.003111, is entirely restriction cost. These are probabilities estimated from finite training data, not ideal models already given the true probabilities.

**Equal complexity does not make candidates interchangeable.** For the single-signal mechanism with 100 training samples, 100 validation samples, and seed 126, both methods select 8-parameter models but retain different features:

| Method | Selected conditions | Population NLL |
|---|---|---:|
| Regularized selection | $x_1,x_2,z_2$ | 0.374889 |
| Direct validation selection | $x_1,z_1,z_2$ | 0.353937 |

The penalty depends only on parameter count. At a given complexity, only the representation with the lowest training loss can enter the penalty path. In this example, the full bank's population-best candidate remains on the path, so restriction cost is zero. Yet validation-selection error within the path is larger. **Fewer candidates do not guarantee a better choice on every repetition.**

## Research direction

The study now connects a concrete problem to an algorithm and its analysis: excessive state freedom → a simple selector → a fixed-representation error bound → a selected-risk decomposition → supporting results and counterexamples.

The next question was narrowed to: **at a fixed complexity, how can a useful state representation avoid being discarded too early on training loss alone?** This addresses the algorithm directly. The study retained the current results for inspection before adding another method or extending the seed range.

## Reproduction and verification

```sh
python experiments/run_selection_validation.py --output-dir outputs/selection_validation
python experiments/plot_selection_validation.py --input-dir outputs/selection_validation
python -m pytest -q
```

All 81 tests passed, including hand-calculated exact-risk checks, monotonicity of penalty-path complexity, the decomposition identity, and invariance of model selection when the population-risk scorer changes. Source fingerprints and runtime versions were recorded. PAWM 1.0 and the pilot were preserved. At this stage, all work remained on the local research branch and had not been submitted to GitHub.
