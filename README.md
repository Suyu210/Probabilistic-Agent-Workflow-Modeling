# Probabilistic Agent Workflow Modeling

**Agent workflow modeling with state abstraction and probabilistic graphs.**

After `inspect_code → edit_code → run_tests`, the next action depends on what the tests returned. Action history describes the route so far; state describes the situation now. PAWM studies how much each helps predict the next tool, and whether those predictions help identify reusable pieces of a workflow.

The experiment runs offline on synthetic traces. Seven count-based models share one evaluation pipeline, from simple action frequencies to joint state-history estimates. Repeated fragments are evaluated through logged-continuation matching and trace compression.

## Two More Correct Predictions, No More Compression

In the reference run of **240 synthetic traces and 514 held-out steps**, the joint model gets 495 steps right. State-only gets 493; the fixed-rule cascade gets 485.

| Model | Accuracy | Macro recall | NLL, lower is better | Brier, lower is better |
|---|---:|---:|---:|---:|
| State-only | 95.91% | 96.92% | **0.4167** | **0.1236** |
| Rule-based cascade | 94.36% | 95.50% | 0.5308 | 0.1748 |
| Joint state-history | **96.30%** | **97.62%** | 0.4805 | 0.1508 |

The extra context helps against this cascade, but state-only still gives the better probability estimates. At the workflow level, joint and cascade dictionaries both compress the 514 test steps to 182 units. The best retrospective-window saved-unit proxy actually falls from 311 to 299 with joint modeling.

![Retrospective window coverage and compression](reports/figures/fusion_cascade_reuse_comparison.png)

These windows are selected using observed future states and actions. They describe structure already present in the logs; executable reuse would need its own success and failure measurements. All results come from one seed and four hand-authored templates. The [full results](reports/README.md) include all seven models, threshold trade-offs, and the negative compression result.

## What the Code Covers

- JSONL/CSV trajectory ingestion and six-field state abstraction.
- Four initial baselines, a bounded-prefix DAG, a fixed-rule cascade, and a joint state-prefix model.
- Accuracy, macro/per-tool recall, top-k accuracy, probability losses, calibration bins, and disagreement diagnostics.
- Forward DAG proposals scored against logged continuations, retrospective stable-window analysis, subworkflow mining, and dictionary compression.
- A reproducible CLI, tests, all result tables, and 13 diagnostic figures.

The small conditional tables make it possible to inspect where a prediction came from: a particular state, a recent action suffix, their joint count, or a fallback distribution. The [methods](docs/03_methods.md) give the smoothing and mixing rules, along with the algorithms and their computational costs.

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
