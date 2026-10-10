# PAWM v1.1.0: regularization under finite evidence

**Regularization matches a model's distinctions, selection capacity, and confidence to the evidence available.** State selection controls which distinctions a model learns; its shortlist limits competition on finite validation data. Confidence regularization then controls how strongly the selected model trusts those distinctions when inputs become unreliable.

PAWM 1.0 already exposed a useful tension: adding action-prefix information to the state model improved next-action accuracy from 95.91% to 96.30%, while NLL worsened from 0.4167 to 0.4805. This research asks why greater information can produce poorer probabilities, then develops an additive two-stage method.

[Full research story](STORY.md) · [PDF](PAWM-research-story.pdf) · [Mathematics and proofs](MATHEMATICS.md) · [Detailed mathematical notes](reading/README.md) · [Research development](RESEARCH_PATH.md) · [Evidence index](EVIDENCE.csv) · [Reproduce](REPRODUCE.md)

## The mathematical thread

A history representation trades information loss against estimation error. For a fixed state map, add-one estimates satisfy

```math
\mathbb E_D[R(\widehat q)]-H(A\mid H)
=I(A;H\mid S)+\mathbb E_D[\mathcal E_{\mathrm{est}}],
\qquad
0\leq\mathbb E_D[\mathcal E_{\mathrm{est}}]\leq\frac{M(K-1)}{n+1}.
```

This motivates a training penalty proportional to the number of conditional-probability parameters. Validation selects from the resulting shortlist. Restricting the shortlist can reduce validation selection error, but can also remove useful fitted candidates. The experiments measure both effects.

Once the representation is fixed, confidence uses a single scalar:

```math
q_\lambda(a\mid s)=(1-\lambda)q(a\mid s)+\lambda/K,
\qquad
\lambda_\beta\in\arg\min_{[0,1]}\{(1-\beta)C(\lambda)+\beta P(\lambda)\}.
```

The objective is convex. Increasing the perturbation weight orders the empirical clean/perturbed trade-off. More specifically, a symmetric binary channel reverses the underlying decision rule with effective probability `u = beta * delta`; it attenuates class contrast by `1 - 2u`. Uniform shrinkage attenuates the same contrast by `1 - lambda`. A matched clean base therefore gives

```math
\lambda^*=2u,\qquad 0\leq u\leq\frac{1}{2}.
```

The horizontal scale and slope follow from the channel, before observing results. Symmetric multiclass channels have an analogous identity. Arbitrary asymmetric channels can require several modes of correction.

![A common probability scale across reference channels](../mechanism_study/figures/channel_invariance.png)

*Thirty fresh seeds per setting. At each effective rule-reversal probability, three reference noise strengths share one fitted base. The lower panels measure their coefficient spread.*

## What the experiments established

| Question | Result | Source |
|---|---|---|
| Does unnecessary state refinement hurt? | At 100 training records, state selection cuts excess NLL by 89.7% / 84.2% relative to all features in the single-signal / XOR tasks. | [State robustness](../multidimensional_results.md) |
| Would keeping more candidates solve selection error? | Top-2 reduces restriction cost in only 2 of 300 conditions; neither changes the final predictor. It remains an ablation. | [Candidate expansion](../expansion_results.md) |
| Do state and confidence control contribute together? | The combined method beats an all-feature model with the same calibration in all 12 prespecified mixed-environment settings. | [Confidence study](../confidence_results.md) |
| What is the clean/robust trade-off? | In one XOR setting, clean NLL changes from 0.32945 to 0.37912, while 20% input-error NLL falls from 0.88150 to 0.69853. | [Full paired results](../confidence_study/comparison.csv) |
| Is the channel scale stable? | At equal positive `u`, the mean within-fit coefficient range across reference strengths is 0.00011–0.00035 across the four task/size groups. | [Independent mechanism test](../mechanism_study/invariance.csv) |
| What does an entire preference path cost? | At 1,000 training records, shared calibration takes 10.58 ms versus 18.47 ms for rebuilding six caches, with identical coefficients. | [Timing](../tradeoff_runtime/runtime_summary.csv) |

The new experiments use independent synthetic decisions with known single-signal or XOR mechanisms. They measure exact population log risk after selection, separating evaluation noise from fitting and validation noise. Standard identities and bounds support the analysis; the study does not claim new information-theoretic or convex-optimization theorems. The progression, unsuccessful attempts, and finite-sample departures remain part of the evidence.

## Why the sequence of experiments matters

The initial pilot supported state selection, but ordinary validation was already competitive. An exact risk decomposition then isolated restriction cost and validation regret. Enlarging the shortlist did not reliably help, so that extension was retained as an ablation. Noise experiments revealed a different issue: a compact model could learn the clean rule well and become overconfident when key inputs were corrupted. This led to scalar confidence control, then to the question of whether its trade-off had a stable probabilistic meaning. The independent channel study tests that final question using settings fixed before execution.

The [research path](RESEARCH_PATH.md) traces these decisions to their protocols, commits, and complete results. The [mathematical note](MATHEMATICS.md) gives the proofs and final algorithm in one place.

## An additive research extension

PAWM v1.1.0 retains the seven original predictors, state/prefix/joint models, workflow dictionary, CLI and reference artifacts from 1.0. New experiments have separate entry points. The original README is archived as [README.v1.0.md](../../../README.v1.0.md), and both release tags retain their frozen contents. The current branch includes the incremental homepage, the version change from 0.1.0 to 1.1.0, six recorded English report translations, and syntax-only repairs to twelve mathematical documents at their original paths. The compatibility audit derives each permitted math repair from the original Git blob and rejects changes to the argument or numerical content. The original experiment is reproduced independently. See [baseline compatibility](BASELINE_COMPATIBILITY.md).

Begin with the [reproduction guide](REPRODUCE.md). It distinguishes fast integrity checks, original functionality, and full research reruns. Timing runs should be performed separately. The original project remains accessible through the [PAWM 1.0 README](../../../README.v1.0.md).
