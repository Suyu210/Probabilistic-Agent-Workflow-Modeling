# Literature Notes and Source Verification

Search date: 2026-06-13.

This note documents the background sources used to justify the project direction. It separates verified source facts from project-level inferences.

## Search Strategy

Search terms:

- `Agent Workflow Memory arXiv 2409.07429`
- `AppWorld benchmark AI agents API appworld`
- `Berkeley Function Calling Leaderboard BFCL`
- `ToolBench OpenBMB ToolLLM`
- `Process Mining Manifesto event logs`
- `Rabiner 1989 hidden Markov model`
- `Brier score probability forecast`
- `workflow optimization for LLM agents survey`

## Source Matrix

| Source | Type | Verification | Relevance |
|---|---|---|---|
| Wang et al., *Agent Workflow Memory* | arXiv / OpenReview | Verified via arXiv and OpenReview pages | Directly supports the idea that reusable workflows can be induced from prior agent experience. |
| Trivedi et al., *AppWorld* | ACL / arXiv / project repo | Verified via arXiv, ACL Anthology, and GitHub/project pages | Candidate dataset: multi-app API environment with rich agent tasks. |
| Patil et al., *Berkeley Function Calling Leaderboard* | PMLR / OpenReview / leaderboard | Verified via PMLR/OpenReview/leaderboard pages | Candidate dataset for function/tool-calling accuracy and stateful multi-step evaluation. |
| Qin et al., *ToolLLM / ToolBench* | OpenReview / arXiv / GitHub | Verified via OpenReview/arXiv/GitHub pages | Candidate dataset family for tool-use sequences and broader tool diversity. |
| Yue et al., *From Static Templates to Dynamic Runtime Graphs* | arXiv preprint | Verified via arXiv page | Positions agent workflows as computation graphs and supports stage-2 DAG framing. |
| IEEE Task Force on Process Mining, *Process Mining Manifesto* | Springer / IEEE task force resource | Verified via task force and Springer pages | Supports treating agent tool traces as event logs for process discovery. |
| van der Aalst, *Process Mining: Data Science in Action* | Springer book / ACM/DBLP records | Verified via processmining.org, ACM/DBLP records | Provides conceptual background for event-log-to-process-model analysis. |
| Rabiner, *A Tutorial on Hidden Markov Models* | Proceedings of the IEEE | Verified via DOI/reference pages and accessible PDFs | Supports optional HMM/latent-state extension. |
| Brier, *Verification of Forecasts Expressed in Terms of Probability* | Monthly Weather Review | Verified via journal page | Supports Brier score as a probability forecast quality metric. |

## Annotated Notes

### Agent Workflow Memory

Wang et al. introduce AWM, a method that induces reusable workflows from prior agent experiences and provides them to future agent runs. The paper reports improvements on web navigation benchmarks and reduced steps on successful WebArena tasks. Project inference: AgentFlowMiner is not trying to reproduce AWM's workflow induction. It narrows the problem to a mathematical precursor: whether state-to-action probabilities expose reusable decision states.

Links:

- https://arxiv.org/abs/2409.07429
- https://openreview.net/forum?id=PfYg3eRrNi
- https://github.com/zorazrw/agent-workflow-memory

### AppWorld

AppWorld provides a controllable multi-app environment with 9 day-to-day apps, 457 APIs, and 750 autonomous agent tasks. It supports programmatic evaluation using state-based tests. Project inference: AppWorld is the strongest stage-2 empirical target because it contains API-rich interactive tasks, closer to agent workflow traces than single-turn function calling.

Links:

- https://arxiv.org/abs/2407.18901
- https://aclanthology.org/2024.acl-long.850/
- https://github.com/StonyBrookNLP/appworld
- https://appworld.dev/

### BFCL

The Berkeley Function Calling Leaderboard evaluates function/tool-calling behavior across real-world settings, including serial/parallel calls and stateful multi-step agentic settings. Project inference: BFCL is useful as a cleaner first public-data import where the action labels are already function/tool calls.

Links:

- https://proceedings.mlr.press/v267/patil25a.html
- https://openreview.net/forum?id=2GmDdhBdDk
- https://gorilla.cs.berkeley.edu/leaderboard.html

### ToolBench / ToolLLM

ToolLLM introduced ToolBench as an instruction-tuning and evaluation resource for tool use. Project inference: ToolBench is a second-stage expansion source because it has wider tool diversity but may need more normalization before trajectory-level state modeling.

Links:

- https://arxiv.org/abs/2307.16789
- https://openreview.net/forum?id=dHng2O0Jjr
- https://github.com/OpenBMB/ToolBench

### Workflow Optimization for LLM Agents

Yue et al. frame LLM agent workflows as structures that interleave LLM calls, retrieval, tool use, code execution, memory updates, and verification. The survey distinguishes reusable templates, realized runtime graphs, and execution traces. Project inference: this directly supports the project split: stage 1 studies execution traces; stage 2 can mine reusable graph/DAG structures.

Link:

- https://arxiv.org/abs/2603.22386

### Process Mining

The Process Mining Manifesto and van der Aalst's book ground the event-log perspective: process mining discovers, checks, and improves processes from event data. Project inference: agent tool-call traces are event logs, so state-transition heatmaps and process graphs are defensible visualizations.

Links:

- https://www.tf-pm.org/resources/manifesto
- https://link.springer.com/chapter/10.1007/978-3-642-28108-2_19
- https://processmining.org/old-version/book.html
- https://dblp.org/rec/books/sp/Aalst16

### Markov and HMM Foundations

The first-stage model is a count-based Markov-style model. Rabiner's HMM tutorial is relevant because the stage-2/optional path could replace hand-defined states with latent states when observed workflow state is incomplete.

Links:

- https://www.scirp.org/reference/referencespapers?referenceid=1581978
- https://www.cs.ubc.ca/~murphyk/Bayes/rabiner.pdf

### Probability Forecast Evaluation

Brier's original probability-forecast verification work supports using Brier score to evaluate probabilistic predictions. Project inference: because the reuse gate depends on confidence, probability calibration matters in addition to accuracy and recall.

Link:

- https://journals.ametsoc.org/view/journals/mwre/78/1/1520-0493_1950_078_0001_vofeit_2_0_co_2.xml

## Synthesis

The sources converge on four claims:

1. Agent workflows are increasingly structured, multi-step computational objects.
2. Prior experience can support reusable workflow guidance.
3. Tool/API traces can be treated as event logs.
4. Probabilistic prediction quality should be evaluated with both classification metrics and probability-quality metrics.

The project contribution is therefore modest but coherent: it converts the broad workflow-memory idea into a small, testable probability modeling pipeline with accuracy, recall, confidence, and cost analysis.

