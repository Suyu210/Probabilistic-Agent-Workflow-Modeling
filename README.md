# Probabilistic Agent Workflow Modeling

**What must a workflow remember?**

After `inspect_code → edit_code → run_tests`, the next action depends on what the tests returned. Recent actions describe the route so far; state describes the situation now. A useful representation of the history may need both. But preserving enough information to predict one action is a different requirement from preserving enough to decide whether a whole sequence can be reused.

PAWM investigates that distinction through **state abstraction, conditional probability models, and workflow graphs**. Seven count-based models are compared on synthetic traces, then connected to sequence discovery and offline compression: does a better next-action model also provide a more useful workflow representation?

[Mathematical formulation](docs/02_formulation.md) · [Full results](reports/README.md) · [Reproduce the experiment](#run)

## One History, Two Descriptions

Let $H$ be the information available before a tool call and $A$ its action label. Two maps compress the history:

$$
S=\phi(H),\qquad P=\psi(H),\qquad Z=(S,P).
$$

$S$ records task, phase, previous tool, previous error, evidence, and budget. $P$ records task and up to four recent actions. Histories mapped to the same context share an estimated action distribution; combining the two maps refines that partition, retaining distinctions that either map alone can lose.

The experiment compares $q(A\mid S)$, $q(A\mid P)$, and a joint estimate $q(A\mid S,P)$ with smoothing and backoff. A fixed-rule cascade provides a separate comparison: it combines the two marginal predictions after fitting them. Count tables keep the role of context, sparse observations, and mixing rules inspectable. These models predict the behavior in the logs; they do not estimate environment dynamics or an optimal policy.

## Three Findings That Change the Question

The reference run contains **240 synthetic traces**, with 168 used for training and 72 for testing: **514 held-out action predictions** across 19 tool labels.

![Joint has the highest action accuracy, state-only has the lowest NLL, and joint and cascade tie on dictionary compression.](docs/figures/prediction_and_compression.png)

**1. State is already a strong baseline.** State-only gets **493 / 514** predictions right (95.91%), compared with 385 for a previous-tool bigram and 446 for the prefix DAG. Adding the previous state gives 492. On these templates, a longer context does not automatically improve prediction.

**2. Joint conditioning helps against the cascade, while state-only retains better probability estimates.** State and prefix predictions disagree on 73 test steps. The joint model gets 54 of those right; the cascade gets 44. Overall, joint reaches **495 / 514** correct predictions and **97.62% macro recall**. It gains ten correct predictions over the cascade, but only two over state-only. State-only still has lower NLL (0.4167 versus 0.4805) and Brier score (0.1236 versus 0.1508).

**3. The prediction gain does not carry through to workflow compression.** Joint and cascade dictionaries both represent the 514 test steps in **182 units**. In a separate retrospective-window analysis, the best saved-unit proxy falls from 311 for cascade to 299 for joint. Those windows use observed future states and actions; they measure structure in the logs, not successful execution of a proposed workflow.

Sources: [prediction metrics](reports/tables/metrics.csv), [disagreement cases](reports/tables/fusion_vs_cascade_conflicts.csv), and [workflow results](reports/README.md#4-retrospective-windows-and-dictionary-compression). All comparisons use one seed and four hand-authored task templates. Threshold scans are exploratory; this run does not establish a generalization gain or measured execution savings.

The errors suggest where to look next. Of the joint model's 19 mistakes, **10 miss a return to `planner`**, all immediately after a failed action. Meanwhile, the graph identifies concrete repeated fragments: `clean_data → fit_model → evaluate_model → plot_results` appears in 37 training traces. Recovery decisions and repeated sequences give the next experiment specific cases to test. [Error analysis and examples](reports/README.md#where-the-joint-model-misses).

## Why More Information Is Not the Whole Answer

For fixed fitted predictors evaluated on the same population, expected log loss satisfies the standard decomposition

$$
\mathcal L_{SP}-\mathcal L_S
=-I(A;P\mid S)+\mathcal E_{SP}-\mathcal E_S.
$$

Here $I(A;P\mid S)$ is the information added by the prefix after observing state, and $\mathcal E_X$ is the expected KL divergence between the true and fitted conditional distributions. Extra information cannot worsen the best achievable loss, but finer contexts can increase estimation and approximation error. The identity explains why more context need not improve a fitted model; its population terms have not been separately measured by this experiment. [Derivation and assumptions](docs/02_formulation.md#5-why-more-information-may-not-improve-the-fitted-model).

There is also a change of target. If $Y^w$ is the execution outcome of a fixed workflow $w$, then

$$
A\perp H\mid Z\quad\not\Rightarrow\quad Y^w\perp H\mid Z.
$$

A representation can retain everything needed for the next action and still discard information needed for workflow success. For example, `inspect_code` may always be the next action, while completing `inspect_code → edit_code → run_tests` also requires write permission. This counterexample motivates collecting independent execution outcomes; it does not establish the cause of the observed compression result. The [decision analysis](docs/06_decision_sufficiency.md) develops the distinction into a cost-sensitive reuse rule and an information-loss bound.

## What the Code Covers

- JSONL/CSV trajectory ingestion and six-field state abstraction.
- Seven models: majority, previous-tool bigram, state-only, second-order state, prefix DAG, fixed-rule cascade, and joint state-prefix.
- Accuracy, macro/per-tool recall, top-k accuracy, probability losses, calibration bins, and disagreement diagnostics.
- Forward DAG proposals scored against logged continuations, retrospective stable-window analysis, subworkflow mining, and dictionary compression.
- A reproducible CLI, tests, and checked-in experiment outputs.

The [methods](docs/03_methods.md) specify the smoothing, mixing, sequence-mining, and compression algorithms, with their computational costs. The result archive includes 22 CSV tables, all seven models' predicted distributions, and 13 diagnostic figures.

## Run

Python 3.10 or newer is declared; the recorded reproduction uses Python 3.14.3 on CPU.

~~~sh
python -m venv .venv
# Activate .venv using your shell, then:
python -m pip install -e ".[dev]"
python -m pytest -q
python -m agent_flow_miner.cli run --n-traces 240 --seed 13
python experiments/verify_reference.py --output-dir outputs
~~~

No API key, external dataset, GPU, or model download is needed. The CLI creates synthetic data under `data/raw`, examples under `data/processed`, and runtime artifacts under ignored `outputs/`. The checked-in results are under `reports/`. [Reproduction details](experiments/README.md) include an input-file round trip and artifact checks.

## Documentation

| Topic | Document |
|---|---|
| Repeated planning, prediction, and reuse | [Problem](docs/01_problem.md) |
| States, conditional distributions, and information loss | [Formulation](docs/02_formulation.md) |
| Seven models and workflow algorithms | [Methods and implementation](docs/03_methods.md) |
| Data splits, metrics, and evaluation limits | [Evaluation](docs/04_evaluation.md) |
| How the comparisons changed the research question | [Research development](docs/05_research_development.md) |
| Information needed for a reuse decision | [Decision sufficiency](docs/06_decision_sufficiency.md) |
| Workflow memory, process mining, and temporal abstraction | [Related work](docs/07_related_work.md) |
| Outcome labels, small neural models, and remaining experiments | [Future work](docs/08_future_work.md) |
| Synthetic templates and event schema | [Data](data/README.md) |

The next empirical step is an executable benchmark export with independent task and workflow outcomes. Neural training, environment dynamics, an AppWorld adapter, and online execution remain open work.
