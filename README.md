# Probabilistic Agent Workflow Modeling

**Agent workflow modeling with state abstraction and probabilistic graphs.**

When a tool-using agent reaches a familiar situation, can its past executions tell us what comes next, and whether several planning decisions can be replaced by one workflow? This project studies those two questions separately, then examines why a better answer to the first does not necessarily improve the second.

PAWM is an offline, count-based research prototype. It implements interpretable state abstraction, bounded action-history graphs, and joint state-history probability estimation. The Python package retains the name `agent_flow_miner` for compatibility.

## Main Finding

On the reproducible **synthetic** experiment (240 traces; 514 held-out steps), joint modeling improves on the implemented rule-based cascade, but its advantage over the strong state-only baseline is small:

| Model | Accuracy | Macro recall | NLL, lower is better | Brier, lower is better |
|---|---:|---:|---:|---:|
| State-only | 95.91% | 96.92% | **0.4167** | **0.1236** |
| Rule-based cascade | 94.36% | 95.50% | 0.5308 | 0.1748 |
| Joint state-history | **96.30%** | **97.62%** | 0.4805 | 0.1508 |

Joint modeling predicts 10 more steps correctly than the cascade, but only 2 more than state-only. It does **not** improve the measured workflow-compression proxies. These are single-seed, same-template results, not external-benchmark or deployment evidence. See the [complete seven-model results and limitations](reports/README.md).

![Retrospective window coverage and compression](reports/figures/fusion_cascade_reuse_comparison.png)

The figure uses observed future states and actions to identify supported windows. It measures retrospective structure, not the success probability of executing a proposed workflow.

## What Is Implemented

- JSONL/CSV trajectory ingestion and six-field state abstraction.
- Four initial baselines, a bounded-prefix DAG, a fixed-rule cascade, and a joint state-prefix model.
- Accuracy, macro/per-tool recall, top-k accuracy, probability losses, calibration bins, and disagreement diagnostics.
- Forward DAG proposals scored against logged continuations, retrospective stable-window analysis, subworkflow mining, and dictionary compression.
- A reproducible CLI, tests, all result tables, and 13 diagnostic figures.

The contribution is an inspectable comparison and an explicit separation of prediction, probability quality, and workflow value. The underlying estimators and information-theoretic tools are standard; no universal fusion advantage or new optimal-control guarantee is claimed.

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

No API key, external dataset, GPU, or model download is needed. The CLI creates synthetic data under `data/raw`, examples under `data/processed`, and runtime artifacts under ignored `outputs/`. The reviewed snapshot is under `reports/`. [Reproduction details](experiments/README.md) include an input-file round trip and all artifact checks.

## Read

| Question | Document |
|---|---|
| What problem, gap, and requirements motivate the study? | [Problem](docs/01_problem.md) |
| What do the variables and probability matrices mean? | [Formulation](docs/02_formulation.md) |
| How do all seven models and workflow algorithms work? | [Methods and implementation](docs/03_methods.md) |
| Which measurements test which claims? | [Evaluation](docs/04_evaluation.md) |
| What changed as the project developed? | [Research development](docs/05_research_development.md) |
| Why is next-action sufficiency not enough for reuse? | [Decision sufficiency](docs/06_decision_sufficiency.md) |
| How does this relate to prior research? | [Related work](docs/07_related_work.md) |
| What remains planned, including small neural models? | [Future work](docs/08_future_work.md) |
| Where do the data come from? | [Data](data/README.md) |

For a 30-60 minute reading, follow Problem → Formulation → Methods → Results → Decision Sufficiency. The repository does not implement a production orchestrator, environment dynamics, neural training, or an AppWorld adapter.
