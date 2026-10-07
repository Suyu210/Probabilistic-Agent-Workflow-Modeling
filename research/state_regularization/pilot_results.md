# PAWM state-complexity regularization: pilot study

## Research question

Does more historical information always improve prediction? This pilot studies finite-state next-action prediction by comparing a fixed coarse state, a fixed fine state, complexity-penalized state selection, and direct selection on a validation set.

The local research branch began from `v1.0.0` (`38560bdbfdc5c635421f4c607dc09e77ecc1d4be`). The original implementation and reference results were preserved. This stage added independent research code and results locally; it did not connect to or push to GitHub.

## Fixed design

The two mechanisms make the action depend on either one historical condition or the XOR of two conditions, followed by a 10% probability of flipping the action. Each independent sample contains one decision, and every input feature is generated before the label. Three added nuisance features test susceptibility to overfitting.

Training sizes are 100, 300, and 1,000, with independent sets of 500 validation and 2,000 test samples per repetition. Each design is evaluated with and without the three nuisance features, using five seeds: 60 conditions and 240 method-result rows in total. Training sizes share data prefixes, and feature settings share data, so these 60 conditions are not 60 independent repetitions.

All state probabilities use add-one smoothing. Candidates include every feature subset, at most 32 models. Training data select a model for each penalty coefficient; validation data select the coefficient; test evaluation follows only after selection. Test curves are diagnostic and were not used to change the pilot parameters.

See [protocol.json](pilot/protocol.json) for the full design, [metrics.csv](pilot/metrics.csv) for individual runs, and [summary.csv](pilot/summary.csv) for summaries.

## Results: complexity needs evidence

The table shows test negative log-likelihood (NLL; lower is better) with three nuisance features and 100 training samples. Values are means ± sample standard deviations across five seeds, not confidence intervals.

| Method | Single-signal mechanism | Two-signal XOR mechanism |
|---|---:|---:|
| Coarse state: first condition only | 0.3407 ± 0.0156 | 0.7017 ± 0.0103 |
| Fine state: all five conditions | 0.4443 ± 0.0206 | 0.4346 ± 0.0160 |
| Regularized selection | 0.3413 ± 0.0154 | 0.3417 ± 0.0196 |
| Direct validation selection | 0.3420 ± 0.0154 | 0.3403 ± 0.0174 |

For the single-signal mechanism, the coarse state already contains the relevant information. Adding nuisance conditions substantially worsens small-sample prediction. Regularized selection retained only the necessary condition in four of five repetitions and added one nuisance condition in the remaining repetition. Its mean parameter count was 2.4, compared with 32 for the full model.

For XOR, the first condition alone gives almost no predictive information. Regularized selection retained both necessary conditions in all five repetitions, using 4 parameters and achieving a mean test accuracy of 90.01%. Simplicity here means retaining the necessary interaction.

Together, these results show the costs of both missing a necessary relationship and estimating unnecessary distinctions. In both settings above, the regularized model had lower test NLL than the full fine-state model on all five seeds.

![Sample size and test loss](pilot/figures/learning_curves.png)

## What the pilot does not establish

**This pilot does not establish that complexity penalization outperforms direct validation selection.** In the XOR setting above, regularized selection is worse by approximately 0.00135 NLL; differences elsewhere are generally small. With 1,000 training samples in the XOR setting, their mean NLL values are 0.3260 and 0.3288, and mean parameter counts are 4 and 10.4. Five seeds do not support a claim of general superiority.

The supported conclusion is that avoiding unnecessary state refinement can be useful. The current penalty has not yet been shown to constitute a better algorithm. These results concern controlled decision distributions, not workflow-macro execution, measured token savings, or generalization to new tasks.

## Mathematical interpretation

For a state representation fixed before seeing the data, IID samples, and add-one probability estimates, expected predictive risk satisfies:

```math
\mathbb E_D[R(\widehat q_D)]-H(A\mid H)
=I(A;H\mid S)+E_{\mathrm{est}},
\qquad
0\leq E_{\mathrm{est}}\leq\frac{M(K-1)}{n+1}.
```

The first term measures information lost through state abstraction; the second is probability-estimation error. Here $M$ is the full state count and $K$ is the number of action classes. This motivates a penalty based on parameter count. The proof is in [theory.md](theory.md). It is a basic derivation from standard inequalities, not a new theorem, and it does not automatically provide the same bound for a representation selected from the data.

![State complexity and predictive loss](pilot/figures/complexity_tradeoff.png)

At each state size, the plotted candidate is chosen by training loss alone, after which its test loss is shown. Training loss need not decrease monotonically with state count: each state receives fixed pseudocounts, so adding states also changes the effect of smoothing. The population-optimal risk is the binary entropy, approximately 0.3251. A finite test-set estimate can fall slightly below this population expectation.

![Penalty strength and retained state count](pilot/figures/penalty_path.png)

## Deliverables and next question

- Implemented projection-based state counts, a penalty on the full parameter count, validation-based coefficient selection, and four comparison methods.
- Completed a short proof, the fixed 60-condition pilot, three exportable figures, and paired seed-level results.
- All 74 tests passed, including the original 45 tests. Changing every test label did not alter model selection.
- A reference rerun checked all 22 CSV tables, every model's predictive probabilities, the validity of 13 figures, and the structure of 4 reports. Images were not required to match pixel for pixel.

The next question was whether, with many candidate representations and limited validation data, penalization can select a smaller model with prediction comparable to or better than direct validation selection. The immediate plan was to explain differences across the existing five seeds, then decide whether a supplementary experiment with a fixed protocol and fresh seeds was warranted. External platforms, neural networks, and execution systems were outside this stage.
