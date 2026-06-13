# Requirements and Specification

## Functional Requirements

| ID | Requirement | Acceptance Check |
|---|---|---|
| FR-1 | Load JSONL/CSV tool-call trajectories. | `read_events()` parses required fields and errors on missing identifiers/actions. |
| FR-2 | Convert events into interpretable states. | `build_examples()` emits `State` tuples with previous-tool and previous-error flags. |
| FR-3 | Train baseline and state-transition models. | CLI run produces rows for `majority`, `bigram_previous_tool`, `state_markov`, `second_order_state`. |
| FR-4 | Report accuracy and recall as core metrics. | `outputs/tables/metrics.csv` includes `accuracy` and `macro_recall`; `per_tool_recall.csv` includes class-level recall. |
| FR-5 | Estimate probabilistic quality. | Metrics include top-k accuracy, NLL, Brier score, mean confidence. |
| FR-6 | Analyze confidence-gated reuse. | `threshold_curve.csv` includes reuse coverage, gated accuracy, conservative recall, correct reuse recall, false reuse rate, and net token savings. |
| FR-7 | Generate visualizations. | Five PNG figures are produced under `outputs/figures/`. |
| FR-8 | Provide a reproducible experiment report. | `outputs/report.md` summarizes data, models, metrics, and threshold findings. |
| FR-9 | Include tests. | `python -m pytest -q` passes. |

## Non-Functional Requirements

| ID | Requirement | Rationale |
|---|---|---|
| NFR-1 | Laptop-friendly runtime. | The first-stage project should run quickly on a normal laptop. |
| NFR-2 | Low dependency surface. | Core code avoids pandas and heavy ML frameworks. |
| NFR-3 | Deterministic demo. | Synthetic data uses a seed so artifacts are reproducible. |
| NFR-4 | Explainable model. | Count-based probabilities and explicit state fields are easy to inspect. |
| NFR-5 | Replaceable data source. | The same pipeline can consume public benchmark exports later. |

## Input Data Contract

Required fields:

```text
trace_id, step_index, task_type, phase, tool_name, tool_type
```

Optional fields:

```text
status, evidence_obtained, budget_remaining, cost_tokens, latency_ms, metadata
```

Supported file formats:

- `.jsonl`
- `.csv`

## Output Contract

Tables:

- `metrics.csv`
- `per_tool_recall.csv`
- `threshold_curve.csv`
- `calibration_bins.csv`
- `confusion_table.csv`
- `predictions.csv`
- `predictions.json`

Figures:

- `state_action_heatmap.png`
- `transition_network.png`
- `confidence_accuracy.png`
- `cost_savings.png`
- `per_tool_recall.png`

Report:

- `outputs/report.md`

## Accuracy and Recall Targets

Because the first run may use synthetic data, the project does not hard-code universal numeric targets. Instead it defines evaluation targets:

1. The state model should be compared against majority and bigram baselines on both accuracy and macro recall.
2. Any accuracy improvement must be interpreted together with macro recall and per-tool recall.
3. A confidence threshold is only useful if it keeps acceptable correct-reuse recall, not merely high gated accuracy.
4. Low-recall tools must be listed as state-abstraction failure cases or data sparsity cases.

For a real public benchmark run, an initial practical target is:

```text
state_markov accuracy > majority accuracy
state_markov macro_recall > majority macro_recall
per-tool recall diagnostics reported for every tool with support >= 5
```

## Risks

| Risk | Mitigation |
|---|---|
| Synthetic data overstates performance. | Label synthetic results as preliminary and add benchmark adapters next. |
| State abstraction too coarse. | Inspect low-recall tools and add fields only when justified. |
| State abstraction too sparse. | Use smoothing and report support counts. |
| High confidence hides minority failures. | Report macro recall and per-tool recall alongside accuracy. |
| Cost savings are speculative. | Treat token savings as a sensitivity analysis until measured logs exist. |

