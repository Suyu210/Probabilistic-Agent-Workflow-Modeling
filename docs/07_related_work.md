# Related Work

## Workflow Experience and Event Logs

[Wang et al., Agent Workflow Memory (2024)](https://arxiv.org/abs/2409.07429) induce reusable routines from prior agent experience and provide them to guide subsequent runs. Their web-navigation experiments connect workflow memory to task performance. PAWM examines a smaller question within that setting: what state and action-history counts reveal about next-tool prediction and repeated fragments, before testing execution.

[Yue et al., From Static Templates to Dynamic Runtime Graphs (2026)](https://arxiv.org/abs/2603.22386) distinguish reusable workflow templates, run-specific graphs, and execution traces. In those terms, PAWM starts with traces and produces statistical contexts and candidate fragments. Its prefix DAG represents action-sequence contexts rather than an optimized runtime execution graph.

Process mining provides a broader account of learning process structure from event logs. The [Process Mining Manifesto (2012)](https://www.tf-pm.org/resources/manifesto) and [van der Aalst, Process Mining: Data Science in Action (2016)](https://link.springer.com/book/10.1007/978-3-662-49851-4) introduce this setting; the [XES standard](https://www.tf-pm.org/resources/xes-standard/about-xes) addresses event-log interchange. PAWM's JSONL/CSV schema and contiguous-fragment mining cover a narrower case than Petri-net discovery, process induction with concurrency, or conformance checking.

## Candidate Evaluation Environments

[Trivedi et al., AppWorld (2024)](https://arxiv.org/abs/2407.18901) describe a simulated multi-app execution environment with programmatic, state-based task evaluation. Those independent outcomes could address a missing part of PAWM's current evaluation: whether a proposed workflow actually completes its task. AppWorld contains simulated activity, rather than real-user logs, and integrating its execution records is still planned work here.

The [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) evaluates function-calling capabilities, including multi-turn categories. Its metrics are not equivalent to PAWM's normalized next-tool classification.

[Qin et al., ToolLLM / ToolBench (2023)](https://arxiv.org/abs/2307.16789) address tool-use data, training, and evaluation. Their dataset construction differs from PAWM's hand-authored synthetic templates. A comparison using either benchmark would need its own adapter and evaluation protocol; the current results are entirely synthetic.

## Mathematical Connections

[Tishby, Pereira, and Bialek, The Information Bottleneck Method](https://arxiv.org/abs/physics/0004057) formalize compression that preserves information about a specified target. This motivates distinguishing action information from workflow-outcome information. PAWM does not optimize an information-bottleneck objective.

[Sutton, Precup, and Singh, Between MDPs and Semi-MDPs (1999)](https://doi.org/10.1016/S0004-3702(99)00052-1) develop temporal abstraction through options. A full option includes initiation conditions, an internal policy, and termination. A contiguous action fragment mined here is not yet an executable option or an SMDP solution.

[Geifman and El-Yaniv, Selective Classification for Deep Neural Networks (2017)](https://arxiv.org/abs/1705.08500) study prediction with a reject option. Risk-coverage evaluation offers a useful analogy for reuse versus replanning; workflow failure requires a different outcome and validation protocol.

Conditional counting, Dirichlet smoothing, variable-length context backoff, cross-entropy, Brier scoring, and entropy identities are established tools. A latent-state HMM or learned encoder could replace explicit state abstraction, but neither is implemented. Probability scoring is used to complement, not replace, class-balanced recall.

[Rabiner, A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition (1989)](https://www.cs.ubc.ca/~murphyk/Bayes/rabiner.pdf) is a reference for latent-state sequence modeling. PAWM instead uses observed, hand-defined state features; its conditional state-action matrix is not an HMM transition matrix. [Brier, Verification of Forecasts Expressed in Terms of Probability (1950)](https://journals.ametsoc.org/view/journals/mwre/78/1/1520-0493_1950_078_0001_vofeit_2_0_co_2.xml) is the historical reference for the probability score reported alongside classification metrics.

## A Related Conceptual Question: Sparse Tool Selection

Tool selection before execution offers a related abstraction problem. For capability matrix $C$, requirement vector $r$, binary tool choices $x$, nonnegative tool costs $c$, and penalty $\lambda\geq0$, a simple covering formulation is

$$
\min_{x\in\{0,1\}^m}c^\top x+\lambda\|x\|_1
\quad\text{subject to}\quad Cx\geq r.
$$

This asks which tools cover the requirements. PAWM asks which history distinctions and repeated sequences support prediction or workflow reuse. A covering tool set can still lack a valid execution order. Semantic intent retrieval, sparse selection, submodular coverage, and permission filtering are upstream conceptual connections; the repository has no implementations or experiments for them.

A future combined study would evaluate each stage separately: retrieval Recall@k, requirement coverage, valid function calls, executable order, and final task success. Success at an earlier stage cannot substitute for the later measurements.

## PAWM's Experimental Focus

The comparison brings state, prefix, and joint estimators into one small pipeline, with the original baselines retained and separate measurements for prediction, probability quality, and workflow compression. Its most informative result is the mismatch among those measurements: the joint model wins on top-action accuracy, state-only on probability loss, and joint adds no dictionary compression over the cascade.

The mathematical analysis explains how information loss, sparse estimation, and the choice of target can produce such a mismatch. A stronger method comparison will need a dedicated literature review, tuned alternatives, and executable outcomes on external tasks; the present single-seed experiment establishes neither general optimality nor benchmark superiority.
