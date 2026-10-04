# Related Work and Positioning

## Workflow Experience and Event Logs

[Wang et al., Agent Workflow Memory (2024)](https://arxiv.org/abs/2409.07429) induce routines from prior agent experience and use them to guide subsequent runs. PAWM does not reproduce their system or web-navigation experiments. It isolates count-based context estimation and offline fragment analysis.

[Yue et al., From Static Templates to Dynamic Runtime Graphs (2026)](https://arxiv.org/abs/2603.22386) distinguish reusable workflow templates, run-specific graphs, and execution traces. This distinction helps locate PAWM: its inputs are traces and its outputs are statistical contexts and candidate fragments, not an adaptive runtime graph optimizer.

The [IEEE Task Force on Process Mining](https://www.tf-pm.org/resources/xes-standard/about-xes) provides an event-log perspective for process analysis and interchange. PAWM uses a small JSONL/CSV schema, not XES conformance checking, Petri-net discovery, or general concurrent-process induction.

The [Process Mining Manifesto (2012)](https://www.tf-pm.org/resources/manifesto) and [van der Aalst, Process Mining: Data Science in Action (2016)](https://link.springer.com/book/10.1007/978-3-662-49851-4) provide broader background for learning about processes from event data. They are background references, not evidence that PAWM implements the full process-mining toolkit.

## Candidate Evaluation Environments

[Trivedi et al., AppWorld (2024)](https://arxiv.org/abs/2407.18901) describe a simulated multi-app execution environment with programmatic, state-based task evaluation. It could supply independent workflow outcomes. It is not a collection of real-user logs, and no AppWorld data or adapter is included here.

The [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) evaluates function-calling capabilities, including multi-turn categories. Its metrics are not equivalent to PAWM's normalized next-tool classification.

[Qin et al., ToolLLM / ToolBench (2023)](https://arxiv.org/abs/2307.16789) address tool-use data, training, and evaluation. Their dataset construction is distinct from PAWM's hand-authored synthetic templates. None of these benchmark scores is claimed for PAWM.

## Mathematical Connections

[Tishby, Pereira, and Bialek, The Information Bottleneck Method](https://arxiv.org/abs/physics/0004057) formalize compression that preserves information about a specified target. This motivates distinguishing action information from workflow-outcome information. PAWM does not optimize an information-bottleneck objective.

[Sutton, Precup, and Singh, Between MDPs and Semi-MDPs (1999)](https://doi.org/10.1016/S0004-3702(99)00052-1) develop temporal abstraction through options. A full option includes initiation conditions, an internal policy, and termination. A contiguous action fragment mined here is not yet an executable option or an SMDP solution.

[Geifman and El-Yaniv, Selective Classification for Deep Neural Networks (2017)](https://arxiv.org/abs/1705.08500) study prediction with a reject option. Risk-coverage evaluation offers a useful analogy for reuse versus replanning; workflow failure requires a different outcome and validation protocol.

Conditional counting, Dirichlet smoothing, variable-length context backoff, cross-entropy, Brier scoring, and entropy identities are established tools. A latent-state HMM or learned encoder could replace explicit state abstraction, but neither is implemented. Probability scoring is used to complement, not replace, class-balanced recall.

[Rabiner, A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition (1989)](https://www.cs.ubc.ca/~murphyk/Bayes/rabiner.pdf) is a reference for latent-state sequence modeling. PAWM instead uses observed, hand-defined state features; its conditional state-action matrix is not an HMM transition matrix. [Brier, Verification of Forecasts Expressed in Terms of Probability (1950)](https://journals.ametsoc.org/view/journals/mwre/78/1/1520-0493_1950_078_0001_vofeit_2_0_co_2.xml) is the historical reference for the probability score reported alongside classification metrics.

## A Related Conceptual Question: Sparse Tool Selection

A related focused-review direction concerns selecting a small sufficient tool set before execution. For capability matrix $C$, requirement vector $r$, binary tool choices $x$, and nonnegative tool costs $c$, a teaching formulation is

$$
\min_{x\in\{0,1\}^m}c^\top x+\lambda\|x\|_1
\quad\text{subject to}\quad Cx\geq r.
$$

This is capability coverage, whereas PAWM compresses histories and planning units under prediction or execution criteria. A covering tool set need not admit a valid execution order. Semantic intent retrieval, sparse selection, submodular coverage, and permission filtering are conceptual upstream connections, not implemented modules or empirical results in this repository.

## Contribution Boundary

The substantive work is the coherent problem decomposition, explicit state/prefix/joint estimators, preserved baseline ladder, workflow-analysis code, and reproducible positive and negative evidence. The later mathematical account explains how information loss and estimation error interact and why a different target may be required for reuse.

No claim of a first-ever fusion method, state-of-the-art performance, published empirical paper, or general optimality is made. Establishing a new method contribution would require a dedicated novelty review, stronger tuned comparisons, and executable external-benchmark evidence.
