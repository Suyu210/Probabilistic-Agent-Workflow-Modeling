"""Work accounting and selection equivalence, without timing thresholds."""

import csv
import json

import pytest

import pawm.confidence_benchmark as benchmark
from pawm.candidate_expansion import fit_training_candidates, penalty_shortlist, score_validation
from pawm.confidence_regularization import ShrunkModel, build_confidence_cache, solve_shrinkage
from pawm.regularization_experiment import COEFFICIENTS, DOMAINS, FEATURE_NAMES, LABELS, generate_examples
from pawm.state_regularization import choose_validation


def data():
    return (generate_examples("interaction", 25, 1900, "confidence_train"),
            generate_examples("interaction", 9, 1900, "confidence_validation"),
            generate_examples("interaction", 3, 1900, "confidence_queries"))


@pytest.mark.parametrize("method", benchmark.METHODS)
def test_work_features_and_confidence_match_shared_bank(method, monkeypatch):
    train, validation, queries = data()
    bank = fit_training_candidates(train, FEATURE_NAMES, DOMAINS, LABELS)
    if method == "fine_robust":
        expected = next(c for c in bank if len(c.features) == len(FEATURE_NAMES))
        count = 0
    else:
        pool = bank if method == "validation_robust" else penalty_shortlist(bank, COEFFICIENTS, len(train), 1)
        expected, count = choose_validation(score_validation(pool, validation)), len(pool)
    cache = [] if method == "regularized" else build_confidence_cache(
        expected.model, validation, 0 if method == "regularized_clean" else 0.5, 0.2)
    shrinkage = solve_shrinkage(cache, 2).shrinkage if cache else 0
    flags, validation_counts, calibration_counts = [], [], []
    old_fit, old_score, old_cache = benchmark.fit_training_candidates, benchmark.score_validation, benchmark.build_confidence_cache

    def record_fit(*args, **kwargs):
        flags.append(kwargs["score_training"])
        return old_fit(*args, **kwargs)

    def record_score(candidates, examples):
        validation_counts.append(len(candidates))
        return old_score(candidates, examples)

    def record_cache(*args):
        result = old_cache(*args)
        calibration_counts.append(len(result))
        return result

    monkeypatch.setattr(benchmark, "fit_training_candidates", record_fit)
    monkeypatch.setattr(benchmark, "score_validation", record_score)
    monkeypatch.setattr(benchmark, "build_confidence_cache", record_cache)
    selected, row = benchmark.benchmark_method(method, train, validation, queries, COEFFICIENTS)
    assert selected.features == expected.features
    assert selected.model.counts_by_state == expected.model.counts_by_state
    assert row["shrinkage"] == shrinkage
    assert row["n_candidates_fitted"] == (1 if method == "fine_robust" else 32)
    assert row["n_candidates_validated"] == count
    assert validation_counts == ([count] if count else [])
    assert flags == ([] if method == "fine_robust" else [method != "validation_robust"])
    assert row["confidence_cache_size"] == len(cache)
    assert calibration_counts == ([len(cache)] if cache else [])
    assert len(cache) == (0 if method == "regularized" else 9 if method == "regularized_clean" else 36)
    assert all(row[field] >= 0 for field in benchmark.TIME_FIELDS)
    predictor = ShrunkModel(expected.model, shrinkage)
    assert row["prediction_checksum"] == pytest.approx(sum(predictor.predict_proba(x)[LABELS[1]] for x in queries))


def test_tiny_matrix_and_summary(tmp_path):
    protocol = json.loads(benchmark.DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    protocol["runtime"].update(sample_sizes=[12], validation_size=8, warmup_rounds=1,
                               measured_rounds=2, prediction_queries=3)
    result = benchmark.run_benchmark(tmp_path, protocol)
    with (tmp_path / "runtime_raw.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert result["measured_run_count"] == len(rows) == 10
    assert {row["round"] for row in rows} == {"0", "1"}
    assert (tmp_path / "runtime_summary.csv").is_file()
    assert json.loads((tmp_path / "protocol.json").read_text(encoding="utf-8")) == protocol
    assert result["source_hash_rule"] == "UTF-8 text with normalized LF newlines"
    assert "hostname" not in result
    numeric_rows = []
    for value in (1, 3, 5, 7, 9, 11, 13):
        row = dict(rows[0])
        row.update({field: value for field in benchmark.TIME_FIELDS})
        numeric_rows.append(row)
    summary = benchmark.summarize_runtime(numeric_rows)[0]
    assert summary["total_ms_median"] == 7
    assert summary["total_ms_q1"] == 4
    assert summary["total_ms_q3"] == 10
    assert summary["total_ms_iqr"] == 6


def test_rejects_unknown_method():
    train, validation, queries = data()
    with pytest.raises(ValueError, match="supported"):
        benchmark.benchmark_method("other", train, validation, queries, COEFFICIENTS)
