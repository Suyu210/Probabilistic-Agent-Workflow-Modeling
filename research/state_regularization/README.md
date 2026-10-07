# PAWM research: state and confidence regularization

This study asks how much history to retain and how strongly to trust the resulting prediction. State selection controls unnecessary distinctions; a separate confidence layer matches probability strength to input uncertainty. The research builds on the frozen PAWM 1.0 snapshot, preserving its implementation and reference results.

[Research overview](synthesis/README.md) · [Full research story](synthesis/STORY.md) · [PDF report](synthesis/PAWM-research-story.pdf) · [Mathematics](synthesis/MATHEMATICS.md) · [Research development](synthesis/RESEARCH_PATH.md) · [Reproduction](synthesis/REPRODUCE.md)

The synthesis follows the full development from state selection through the unsuccessful candidate-expansion ablation to confidence shrinkage and channel invariance. The stage reports below retain their original questions, results, and conclusions.

## Question and method

For a pre-action history representation $S=\phi(H)$, estimate action probabilities with add-one smoothing. Select among a small, fixed family of state projections using

```math
\widehat L_{\mathrm{train}}(\phi)
+ c\frac{C(\phi)}{n},
\qquad
C(\phi)=|\mathcal S_\phi|\,(|\mathcal A|-1).
```

The action alphabet and feature domains are fixed before observing data. Complexity counts all possible states, including those absent from the training sample. Choose the coefficient $c$ by validation negative log-likelihood (NLL); use the test set only after selection. No refitting on validation data is performed in this pilot.

[The mathematical note](synthesis/reading/theory.md) separates information lost by state abstraction from finite-sample estimation error. Its bound applies to each fixed representation, not automatically to a representation selected from data. The penalty is a motivated algorithmic choice, not a claimed new theorem.

## Controlled experiments

Each independent episode contains one decision. Draw five independent fair bits before drawing the action: two potential signal bits and three irrelevant bits. These bits are carried in the existing PAWM state fields solely to exercise the same prediction interface. They are controlled contexts, not sampled real workflows, and their labels do not describe measured tool outcomes.

| Setting | Rule before 10% label noise | Purpose |
|---|---|---|
| Single signal | Action follows the first bit | Check whether irrelevant information is discarded |
| Interaction | Action follows the XOR of the first two bits | Check whether a necessary joint condition is retained |

For each setting, expose either the two initial features or all five features. Enumerate all subsets of the available features, including the empty state. This gives 4 or 32 candidates, so interactions do not depend on a greedy feature search.

The protocol is fixed before the pilot:

- Training sizes: 100, 300, and 1,000 independent decisions.
- Five seeds: 0 through 4; 500 validation decisions and 2,000 test decisions per setting and seed.
- Independent random streams for training, validation, and test; nested training prefixes across sample sizes and shared samples across noise-feature conditions.
- Coefficients: 0, 0.1, 0.3, 1, 3, 10, 30, and 100, applied as $cC/n$.
- Laplace smoothing is fixed at 1 for every method. State-complexity selection is an additional form of regularization.

Compare four methods on identical samples:

1. **Coarse:** keep only the first signal feature.
2. **Fine:** keep every available feature.
3. **Regularized:** minimize penalized training NLL, then select the coefficient on validation NLL.
4. **Validation only:** select directly by validation NLL from the same candidate bank.

The fourth method tests whether an advantage requires the penalty or can be explained by ordinary validation selection. Primary measurements are test NLL and selected parameter count; accuracy is secondary. Seed-level paired differences are exploratory evidence, not a claim of universal superiority. These data do not measure macro execution reliability or token savings.

## Run and inspect

From the repository root, using an environment with the dependencies in `pyproject.toml`:

```sh
python experiments/run_state_regularization.py --output-dir outputs/state_regularization
python experiments/plot_state_regularization.py --input-dir outputs/state_regularization
python -m pytest -q
```

The checked-in pilot is stored separately under [`pilot/`](pilot/). Its protocol, per-seed metrics, candidate scores, penalty paths, paired differences, and source hashes make the result inspectable. [Pilot findings](pilot_results.md) distinguish measured outcomes from remaining questions. Diagnostic test curves are not a second opportunity to tune the frozen protocol.

## Follow-up: what does candidate restriction add?

The [fixed follow-up protocol](validation_protocol.json) compares the unchanged selectors using 30 fresh seeds and validation sizes 20, 100, and 500. After selection, the known finite distribution permits exact population-risk evaluation. The [selection analysis](synthesis/reading/selection_theory.md) decomposes the difference into shortlist restriction cost and the two validation selection errors.

[Follow-up findings](validation_results.md) report all 12 settings, pointwise uncertainty intervals, and concrete failure cases. Average models are smaller in every setting, but a general predictive advantage is not established. The checked-in data are under [`validation_study/`](validation_study/); the original pilot is unchanged.

```sh
python experiments/run_selection_validation.py --output-dir outputs/selection_validation
python experiments/plot_selection_validation.py --input-dir outputs/selection_validation
```

## Candidate expansion, generalization, and computation

The [next fixed protocol](expansion_protocol.json) retains the two best training candidates at each complexity visited by the original penalty path. Its 300 fresh paired conditions cover five training sizes, exact risk under the original distribution, a prespecified nuisance-frequency shift, and the worst nuisance group. A separate runtime matrix measures independent operational fits and validation selection.

The [results report](expansion_results.md) and [mathematical analysis](synthesis/reading/expansion_theory.md) explain why a larger pool can reduce oracle restriction cost while increasing validation selection error. Top two did not improve the sample-efficiency threshold or establish a predictive advantage over the original shortlist. It remains an ablation, not a replacement default. State selection did improve sample efficiency relative to using every feature; full validation selection shared much of that benefit. Shortlists reduced validation work, while exhaustive training remained exponential in the feature count.

Statistical data are under [`expansion_study/`](expansion_study/), with the independently measured timings under [`expansion_runtime/`](expansion_runtime/). Run timing only after other experiments and tests have finished:

```sh
python experiments/run_candidate_expansion.py --output-dir outputs/candidate_expansion
python experiments/benchmark_candidate_expansion.py --output-dir outputs/candidate_expansion_runtime
python experiments/plot_candidate_expansion.py --study-dir outputs/candidate_expansion --runtime-dir outputs/candidate_expansion_runtime
```

Both shortlist methods use training NLL computed directly from sufficient counts; direct validation skips that unnecessary score. The original pilot and follow-up implementations and results remain intact. The emerging mathematical question is why predictive risk can fall while recovery of the smallest sufficient feature set worsens.

## Main algorithm: robustness and multidimensional advantages

The [multidimensional report](multidimensional_results.md) brings the main regularized selector back into focus. At 100 training observations, it reduces excess log loss by 89.7% in the single-signal task and 84.2% in the interaction task relative to retaining all features. Across-seed risk standard deviations fall by 61.9% and 48.1%, respectively. In all eight nonzero training-label-corruption settings with uncorrupted deployment inputs, its risk increase is smaller than the all-feature model's.

The [noise-channel analysis](synthesis/reading/robustness_theory.md) explains these benefits through pooling observations across irrelevant state distinctions. It also relates input-noise degradation to model confidence, motivating a focused study of probability shrinkage after state selection. All 36 noise settings, including changes in method ranking, appear in the report and [`robustness_study/`](robustness_study/).

```sh
python experiments/run_robustness.py --output-dir outputs/robustness
python experiments/plot_robustness.py --input-dir outputs/robustness
```

The [robustness protocol](robustness_protocol.json) was committed before execution. Existing models, earlier protocols and result sets are preserved.

## Two layers: state and confidence regularization

The [confidence study](confidence_results.md) adds one scalar after state selection, balancing original validation loss with a fixed input-corruption expectation. Its objective is convex, with a derivative-bisection solver reaching coefficient-bracket width below one millionth in 20 steps. The [mathematical note](synthesis/reading/confidence_theory.md) connects the clean-risk cost and noisy-input benefit to the noise channel.

Across 12 fixed-mixture settings, the combined method improves on state selection alone in ten, ties in one, and changes little adversely in one. It outperforms an all-feature model with the same confidence procedure in all twelve. Clean NLL generally increases while corrupted-input NLL improves; the report presents both sides. The original state model remains the clean-input comparator. All fitted shrinkage coefficients are below one, preserving the selected base model's action ranking.

```sh
python experiments/run_confidence.py --output-dir outputs/confidence
python experiments/benchmark_confidence.py --output-dir outputs/confidence_runtime
python experiments/plot_confidence.py --input-dir outputs/confidence
```

Run the independent timing matrix after other jobs finish. The [protocol](confidence_protocol.json) was committed before execution; [`confidence_study/`](confidence_study/) and [`confidence_runtime/`](confidence_runtime/) retain the complete paired results and timing records.

## The meaning and stability of the confidence path

The [trade-off report](tradeoff_results.md) traces six fixed preferences and separates calibration weight from the actual environment mixture. Its [convex analysis](synthesis/reading/tradeoff_theory.md) orders the empirical clean and perturbed losses. The [channel derivation](synthesis/reading/tradeoff_mechanism.md) supplies a common probability scale: effective rule-reversal exposure `u = beta * delta`. A matched clean predictor under symmetric binary noise has `lambda = 2u`, obtained by matching the channel's contrast attenuation with confidence shrinkage. The same mechanism extends to symmetric multiclass channels; general channels can require several contraction modes.

The [main protocol](tradeoff_protocol.json) and [independent mechanism protocol](mechanism_protocol.json) were frozen before their respective experiments. All weights, exposures and channel strengths are specified in advance. The 0.01 validation-loss budget is an operating example; it is separate from the tests of the channel mechanism.

```sh
python experiments/run_tradeoff.py --output-dir outputs/tradeoff
python experiments/run_tradeoff_mechanism.py --output-dir outputs/tradeoff_mechanism
python experiments/benchmark_tradeoff.py --output-dir outputs/tradeoff_runtime
python experiments/plot_tradeoff.py --input-dir outputs/tradeoff
python experiments/plot_tradeoff_mechanism.py --input-dir outputs/tradeoff_mechanism
```

Run timing separately after other jobs finish. Complete results are retained under [`tradeoff_study/`](tradeoff_study/), [`mechanism_study/`](mechanism_study/), and [`tradeoff_runtime/`](tradeoff_runtime/). Each study refuses to overwrite a nonempty output directory.

## Two-week scope

| Stage | Work | Deliverable |
|---|---|---|
| Days 1–3 | Define the objective, candidate family, and a finite-state error bound | Short mathematical note |
| Days 4–7 | Implement projected count models and controlled examples | Runnable method and focused tests |
| Days 8–11 | Run the fixed comparisons and examine failure cases | Three figures and paired results |
| Days 12–14 | Explain what the penalty adds and where it fails | A short research report |

External benchmark integration, neural models, execution-risk certification, and deployment are outside this first study. The next mathematical question is whether the observed selection behavior can be characterized more sharply without losing important interactions.
