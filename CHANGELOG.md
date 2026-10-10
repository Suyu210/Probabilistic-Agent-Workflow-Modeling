# Version history

## Documentation corrections after 1.1.0

The twelve mathematical notes now render correctly at their original GitHub paths. The repair uses supported operator notation, math fences, and protected comparisons and punctuation. Main navigation points to these canonical documents; the earlier reading editions remain available for existing links. The compatibility audit verifies each repaired document against a syntax-only transformation of its frozen original. Both release tags, the algorithms, and the experimental results are preserved.

## 1.1.0 — Regularization under finite evidence

Released 7 October 2026.

The question moves from representing workflow history to deciding how many distinctions finite data can support, and how much confidence should survive input uncertainty.

- **State regularization:** a finite-sample estimation bound motivates a complexity penalty; restriction cost and validation regret explain the effect of candidate screening.
- **Confidence regularization:** a convex, one-parameter calibration problem makes the clean/perturbed risk trade-off explicit without refitting the state model.
- **Channel interpretation:** effective rule-reversal probability gives the regularization coefficient a probability scale, tested with fresh seeds and independent reference channels.
- **Research record:** seven controlled studies, three timing studies, proofs, failed extensions, a 44-entry evidence index, and an English research report document the sequence of questions and results.
- **Compatibility:** the seven original predictors, workflow mining, CLI, and reference results remain available. The frozen `v1.0.0` tag is preserved; its original homepage is archived as [README.v1.0.md](README.v1.0.md). The current homepage presents the increments explicitly, and package metadata now records `1.1.0`.

[Release account](docs/releases/v1.1.0.md) · [Research story](research/state_regularization/synthesis/STORY.md) · [Compatibility audit](research/state_regularization/synthesis/BASELINE_COMPATIBILITY.md)

## 1.0.0 — Workflow-modeling baseline

Released 6 October 2026. Frozen commit: `38560bdbfdc5c635421f4c607dc09e77ecc1d4be`.

State–action matrices, bounded-prefix graphs, and joint conditional models connect next-action prediction with repeated workflow structure. The reference experiment compares seven predictors on 240 synthetic traces and tests held-out dictionary compression. Mathematical notes distinguish information gain, estimation error, and workflow-outcome sufficiency.

[Frozen version](https://github.com/Suyu210/Probabilistic-Agent-Workflow-Modeling/tree/v1.0.0) · [Original overview](README.v1.0.md)
