# Reproduce PAWM v1.1.0

Run commands from the repository root. The existing project supports Python 3.10+ and declares its dependencies in `pyproject.toml`; the recorded experiments used Python 3.14.3. All statistical examples are generated locally. No external account or downloaded model is required.

```sh
python -m venv .venv
# Activate the environment using the command for your shell.
python -m pip install -e ".[dev]"
```

## 1. Check the delivered tree

```sh
python experiments/audit_research_delivery.py --help
python -m pytest -q
```

The audit checks frozen baseline content and archived research provenance, including the recorded English report translations, the v1.1.0 README and version-metadata changes, and the subsequent syntax-only repairs to twelve mathematical documents. The original README is preserved in [README.v1.0.md](../../../README.v1.0.md). The exact audit command and recorded release result are included in [BASELINE_COMPATIBILITY.md](BASELINE_COMPATIBILITY.md). Git-based baseline checks require the repository history and both release tags; a ZIP without Git history can still run the experiments and compare outputs with the reference artifacts.

## 2. Reproduce the original functionality

Use separate output and generated-data directories:

```sh
python -m pawm.cli run --n-traces 240 --seed 13 --data-dir outputs/baseline-reproduction/data --output-dir outputs/baseline-reproduction
python experiments/verify_reference.py --output-dir outputs/baseline-reproduction
```

The verification compares the 22 CSV tables and all seven models' probability predictions with the frozen reference, decodes the 13 figures, and checks the four generated reports. Image pixels need not be identical across plotting-library versions.

## 3. Reproduce the sequence of research questions

Choose new, empty output directories. The checked-in results stay under `research/state_regularization`; reruns belong under `outputs`.

| Stage | Command |
|---|---|
| State-selection pilot | `python experiments/run_state_regularization.py --output-dir outputs/reproduce/pilot` |
| Finite-validation selection | `python experiments/run_selection_validation.py --output-dir outputs/reproduce/selection` |
| Candidate expansion | `python experiments/run_candidate_expansion.py --output-dir outputs/reproduce/expansion` |
| State robustness | `python experiments/run_robustness.py --output-dir outputs/reproduce/robustness` |
| Confidence regularization | `python experiments/run_confidence.py --output-dir outputs/reproduce/confidence` |
| Preference and environment paths | `python experiments/run_tradeoff.py --output-dir outputs/reproduce/tradeoff` |
| Independent channel mechanism | `python experiments/run_tradeoff_mechanism.py --output-dir outputs/reproduce/mechanism` |

The pilot's default arguments match its recorded protocol; subsequent runners load their checked-in protocols. These define the sample sizes, seeds, model family, evaluation and stopping rule. A rerun preserves these choices; changing them constitutes a new experiment. The final two studies refuse to overwrite nonempty directories.

The five-feature mechanisms permit enumeration of the complete context distribution. Exact population risks are calculated only after the model choices have been fixed. They serve as evaluations, not inputs to representation or confidence selection. Training prefixes and seeds are paired across comparison conditions; rows across sample sizes are not independent experimental replicates.

## 4. Figures and independent timing

```sh
python experiments/plot_tradeoff.py --input-dir outputs/reproduce/tradeoff
python experiments/plot_tradeoff_mechanism.py --input-dir outputs/reproduce/mechanism
```

The scripts save PNG and PDF figures. Earlier figure commands are listed beside their original stage reports in the [research index](../README.md).

Run timing when other experiments and tests have finished:

```sh
python experiments/benchmark_candidate_expansion.py --output-dir outputs/reproduce/expansion_runtime
python experiments/benchmark_confidence.py --output-dir outputs/reproduce/confidence_runtime
python experiments/benchmark_tradeoff.py --output-dir outputs/reproduce/tradeoff_runtime
```

Runtime protocols use warmup rounds and randomized method order. The saved timings are machine-specific; source equality and deterministic predictions can be checked independently of elapsed time.

## 5. Rebuild the research PDF

The English PDF is generated from [STORY.md](STORY.md). Formula rendering uses Matplotlib; document layout uses ReportLab. Install ReportLab in the document-building environment if needed, then run:

```sh
python experiments/build_research_story.py --stage formulas
python experiments/build_research_story.py --stage pdf
```

A TrueType font is required; the builder looks for Arial on Windows or DejaVu Sans on Linux. Pass `--font` to select another installed font. Formula caches and page previews are written under `outputs`, outside the research evidence. The delivered PDF includes embedded text fonts and rasterized mathematical expressions; the editable expressions and proofs remain in Markdown.
