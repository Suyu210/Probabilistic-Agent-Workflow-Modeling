# Reproducing the Reference

## Environment

Create an environment in the repository root:

~~~sh
python -m venv .venv
~~~

Activate with `.venv\Scripts\Activate.ps1` on Windows PowerShell, or `source .venv/bin/activate` on POSIX shells. Alternatively, invoke the environment's Python executable directly.

~~~sh
python -m pip install -e ".[dev]"
python -m pytest -q
~~~

Dependency ranges and packaging are defined in [pyproject.toml](../pyproject.toml). Exact versions used for the reference run are recorded in [reference_run.json](../reports/reference_run.json). Other platforms and versions have not yet been checked.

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

These output paths and the `agent_flow_miner` package name remain stable across the model extensions. [Results](../reports/README.md) brings the comparisons together.

## File-Input Round Trip

After the default run:

~~~sh
python -m agent_flow_miner.cli run --raw-path data/raw/sample_agent_traces.jsonl --output-dir outputs/from_jsonl --data-dir outputs/from_jsonl/data
python experiments/verify_reference.py --output-dir outputs/from_jsonl
~~~

This exercises the input parser, including zero-based event indices, and should reproduce the same tables. A CSV export of the same events has also been run through the full pipeline and matches the reference. A user-supplied dataset will generally produce different results and should not be compared with this synthetic snapshot as a regression target.

## Recorded Local Validation

On 2026-10-04, the environment passed **45 tests**: 15 original tests, 19 input/semantics checks, and 11 reference-verifier cases. In the final check, the tests took 7.10 seconds and the full CLI run took approximately **10.87 seconds wall time**, including all figures. They ran concurrently on the recorded Windows CPU environment, so these timings are observations rather than isolated performance measurements.

The default, JSONL-input, and CSV-input runs passed the reference verifier: 22 CSV tables, all seven models' prediction distributions, 13 figure files, and four generated reports. All 23 numerical output files matched the baseline byte-for-byte.

The verifier uses the manifest's explicit output list, so a missing reference file cannot silently reduce the check. It compares ordered CSV headers and rows, checks the model/sample counts, and recursively compares prediction JSON with relative tolerance $10^{-10}$ and absolute tolerance $10^{-12}$. It also decodes each PNG and checks that every generated report has its expected sections and text. Missing files, fake PNGs, empty reports, altered predictions, and invalid empty-table headers are covered by failure tests. Image pixels can differ across rendering-library versions; decoding and numerical agreement do not replace visual inspection of the 13 published figures.

## Extending the Evaluation

Use a different output directory for another seed or imported dataset; keep the reference available for comparison. The synthetic generator and schema are described in [Data](../data/README.md). Task-held-out evaluation, independent development selection, executable macros, and neural models remain [planned](../docs/08_future_work.md).

The current study is not a multi-seed benchmark merely because arbitrary seeds can be passed to the CLI. New evidence must be labeled with its actual conditions.
