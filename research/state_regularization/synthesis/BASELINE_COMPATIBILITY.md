# Baseline compatibility

PAWM 1.1 preserves the algorithms and results of PAWM 1.0 and reproduces its complete reference experiment. The original seven models, workflow mining, compression analysis, command-line interface, and checked-in results remain available through their existing paths. The root homepage now introduces both stages; the complete original homepage is preserved at [README.v1.0.md](../../../README.v1.0.md).

| Check | Result |
|---|---|
| Frozen release | `v1.0.0`, commit `38560bdbfdc5c635421f4c607dc09e77ecc1d4be` |
| Release files | **69** of **76** original paths retain their exact committed blobs and working contents after Git's line-ending filters; **5** mathematical documents receive only checked rendering-syntax repairs, the original README is archived intact, and `pyproject.toml` changes only `version = "0.1.0"` to `version = "1.1.0"` |
| Earlier research | Of **240** protected files from `a439c80bd393fbc0e15aa7804f48df4ed1724b93`, **220** remain unchanged, **12** receive only checked mathematical rendering repairs, **2** receive the specified release updates, and **6** result reports have exact, separately recorded English translations; this inventory includes the release files |
| Archived experiments | **10** study/runtime directories, **81** source-hash checks, **49** CSV files, and **15** PNG/PDF figure pairs preserved |
| Reference reproduction | **22** CSV tables and all seven models' prediction distributions match byte for byte: **23** numerical artifacts |
| Predictions | **514** held-out records per model; **3,598** records in total |
| Other reference outputs | **13** PNG figures pass inventory and decoding checks; **4** generated reports retain all required sections |
| Release test suite | **275 passed**, zero failures, errors, or skips at the 1.1 release; see the [release receipt](verification/release_check_receipt.json) |

The earlier snapshot's navigation page, `research/state_regularization/README.md`, introduces the completed research story. Six presentation files under the same directory are translated: `pilot_results.md`, `validation_results.md`, `expansion_results.md`, `multidimensional_results.md`, `confidence_results.md`, and `tradeoff_results.md`. Their original blobs remain recorded in the historical manifest; a separate translation manifest records both each original blob and its approved English blob. No release file is eligible for a translation exception. The protocols, implementations, numerical result sets, and archived figures remain unchanged.

After the 1.1 release, twelve mathematical documents were repaired at their original paths so that GitHub can display their formulas. The audit derives their expected contents directly from the pinned original Git blobs, allowing only the specified math delimiters, supported operator notation, and escaped comparisons and punctuation. A changed coefficient, proof sentence, link, or unlisted file fails this check. These are presentation repairs; the mathematical arguments and results are preserved. The frozen `v1.0.0` and `v1.1.0` tags retain their original contents. The earlier reading editions remain available for existing links, with their source hashes explicitly pinned to `v1.1.0`.

The two release updates have separate checks. Both the committed and working `README.v1.0.md` must match the original README blob from the pinned 1.0 release. The new homepage must match its committed content, and that blob is recorded in each audit receipt. The expected package file is constructed directly from the pinned original by replacing only the version string; any other committed or working change fails. Both release tags and both historical manifests remain unchanged.

The reproduction writes to `outputs/review-baseline/`, including its generated data. It does not overwrite `reports/` or the original data directories. Figure verification checks complete, readable PNG outputs; it does not claim pixel identity. Numerical comparisons also pass the original verifier's tolerance of relative `1e-10` and absolute `1e-12`.

## Reproduce the checks

From the repository root, with the project dependencies installed, use a fresh output directory:

```sh
python -B -m pawm.cli run --n-traces 240 --seed 13 --output-dir outputs/review-baseline --data-dir outputs/review-baseline/data
python -B experiments/verify_reference.py --output-dir outputs/review-baseline
python -B -m pytest -q --basetemp outputs/pytest-delivery-full -p no:cacheprovider --junitxml outputs/review-verification/tests.xml
python -B experiments/audit_research_delivery.py --baseline-output outputs/review-baseline --test-xml outputs/review-verification/tests.xml --receipt outputs/review-verification/current-audit.json
```

The [preservation manifest](verification/baseline_manifest.json) records every original protected Git blob, including the six original reports. The [translation manifest](verification/translation_manifest.json) fixes the exact six English replacements. The [release receipt](verification/release_check_receipt.json) records both release updates and the translation commit states alongside the source-hash, protocol, artifact-count, reproduction, and test results. The [earlier local-review receipt](verification/check_receipt.json) remains as historical evidence from before homepage promotion and versioning. The [audit program](../../../experiments/audit_research_delivery.py) checks committed files **and** actual working contents, so an uncommitted modification cannot pass merely because the release tag is unchanged. Its fault-injection tests reject changed contents, missing files, changed committed blobs, altered study sources, unauthorized translation paths, changed original provenance, baseline translation exemptions, an altered README archive, and package changes beyond the exact version replacement.

The normal audit requires the recorded English versions to be committed. For local review before that commit, add `--allow-pending-translations`; each translation is explicitly marked `pending` or `committed` in the receipt, and its working content must still match the exact recorded English blob. Any further revision requires an explicit update to that record.

Earlier raw-byte source hashes are checked with explicit LF/CRLF equivalence for portable checkouts; later normalized hashes use their recorded LF rule. No content change is accepted as a line-ending difference.
