# Reproducing the Reference

## Environment

Install from this repository, independently of any earlier working directory:

~~~sh
python -m venv .venv
~~~

Activate with `.venv\Scripts\Activate.ps1` on Windows PowerShell, or `source .venv/bin/activate` on POSIX shells. Alternatively, invoke the environment's Python executable directly.

~~~sh
python -m pip install -e ".[dev]"
python -m pytest -q
~~~

Dependency ranges and packaging are defined in [pyproject.toml](../pyproject.toml). The observed reference environment is recorded in [reference_run.json](../reports/reference_run.json); it is an environment record, not a second dependency manager. Only the recorded platform/version has been verified in this preparation.

## Experiment: synthetic-240-seed13

~~~sh
python -m agent_flow_miner.cli run --n-traces 240 --seed 13
python experiments/verify_reference.py --output-dir outputs
~~~

No input file is needed. Fixed code parameters are: train fraction 0.70; four template families; suffix depth 4; joint support threshold 2; smoothing 1.0 for majority/bigram and 0.5 otherwise. [Methods](../docs/03_methods.md) documents all fixed mixing weights and macro filters. The CLI exposes trace count, seed, input path, data path, and output path; other parameters are not configurable through an unused config file.

Expected data: 240 traces, 1,713 events; 1,199 train and 514 test steps. Expected test-ranked model: `state_conditioned_workflow_graph`. Ranking is exploratory and uses the test metrics.

The run generates:

- `data/raw/sample_agent_traces.jsonl` and `data/processed/examples.csv`.
- 22 CSV tables and `predictions.json` under `outputs/tables`.
- 13 PNG figures under `outputs/figures`.
- `outputs/report.md` and three reports under `outputs/increments`: `dag_model_report.md`, `dag_workflow_reuse_e2e_report.md`, and `unified_probabilistic_workflow_graph_report.md`.

The old output filenames and package imports are retained for compatibility. The consolidated interpretation is [Results](../reports/README.md), rather than several competing narrative reports.

## File-Input Round Trip

After the default run:

~~~sh
python -m agent_flow_miner.cli run --raw-path data/raw/sample_agent_traces.jsonl --output-dir outputs/from_jsonl --data-dir outputs/from_jsonl/data
python experiments/verify_reference.py --output-dir outputs/from_jsonl
~~~

This exercises the input parser, including zero-based event indices, and should reproduce the same tables. CSV serialization and loading are covered by tests. A user-supplied dataset will generally produce different results and should not be compared with this synthetic snapshot as a regression target.

## Recorded Local Validation

On 2026-10-04, a newly created environment passed **34 tests** (the 15 preserved tests plus 19 added cases) in 5.75 seconds. The default CLI run took approximately **9.76 seconds wall time**, including all figures, on this Windows CPU run. This is a single local observation, not a performance benchmark or speedup comparison.

The default and JSONL-input runs both passed the reference verifier: 22 CSV tables, all seven models' prediction distributions, 13 figure files, and four generated reports. Initial regenerated numerical files also matched the pre-existing reference byte-for-byte.

The verifier compares ordered CSV fields/rows and recursively compares prediction JSON with relative tolerance $10^{-10}$ and absolute tolerance $10^{-12}$. It checks figure/report presence; numerical equality of tables is distinct from visual inspection. Image pixels can differ across rendering-library versions. Published figures receive separate visual inspection.

## Extending the Evaluation

Use a different output directory for another seed or imported dataset; do not silently replace the reviewed reference. The synthetic generator and schema are described in [Data](../data/README.md). Task-held-out evaluation, independent development selection, executable macros, and neural models remain [planned](../docs/08_future_work.md).

The current study is not a multi-seed benchmark merely because arbitrary seeds can be passed to the CLI. New evidence must be labeled with its actual conditions.
