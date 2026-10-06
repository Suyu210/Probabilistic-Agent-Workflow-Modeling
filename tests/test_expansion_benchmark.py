"""Structural timing checks; no machine-dependent speed assertions."""

import csv
import json

import pytest

import pawm.expansion_benchmark as benchmark
from pawm.candidate_expansion import fit_training_candidates, penalty_shortlist, score_validation
from pawm.regularization_experiment import COEFFICIENTS, DOMAINS, FEATURE_NAMES, LABELS, generate_examples
from pawm.state_regularization import choose_validation


def data():
    return (generate_examples("interaction", 30, 900, "runtime_train"),
            generate_examples("interaction", 12, 900, "runtime_validation"),
            generate_examples("interaction", 3, 900, "runtime_queries"))


@pytest.mark.parametrize("method", benchmark.METHODS)
def test_actual_work_and_selected_model_match_shared_bank(method, monkeypatch):
    train, validation, queries = data()
    features = FEATURE_NAMES[:3]
    bank = fit_training_candidates(train, features, DOMAINS, LABELS)
    by_features = {candidate.features: candidate for candidate in bank}
    if method in ("coarse", "fine"):
        expected = by_features[(FEATURE_NAMES[0],) if method == "coarse" else tuple(sorted(features))]
        pool_size = 0
    else:
        pool = bank if method == "validation_only" else penalty_shortlist(
            bank, COEFFICIENTS, len(train), 2 if method == "expanded_top2" else 1)
        expected, pool_size = choose_validation(score_validation(pool, validation)), len(pool)
    scoring_flags, validation_counts = [], []
    original_fit, original_score = benchmark.fit_training_candidates, benchmark.score_validation

    def observed_fit(*args, **kwargs):
        scoring_flags.append(kwargs["score_training"])
        return original_fit(*args, **kwargs)

    def observed_score(candidates, examples):
        validation_counts.append(len(candidates))
        return original_score(candidates, examples)

    monkeypatch.setattr(benchmark, "fit_training_candidates", observed_fit)
    monkeypatch.setattr(benchmark, "score_validation", observed_score)
    selected, row = benchmark.benchmark_method(method, train, validation, queries, features, COEFFICIENTS)
    assert selected.features == expected.features
    assert selected.model.counts_by_state == expected.model.counts_by_state
    assert row["n_candidates_validated"] == pool_size
    assert row["n_candidates_fitted"] == (1 if method in ("coarse", "fine") else 8)
    assert validation_counts == ([pool_size] if pool_size else [])
    assert scoring_flags == ([] if method in ("coarse", "fine") else [method != "validation_only"])
    assert all(row[field] >= 0 for field in benchmark.TIME_FIELDS)
    assert row["prediction_queries"] == 3
    assert row["prediction_checksum"] == pytest.approx(sum(
        expected.model.predict_proba(example)[LABELS[1]] for example in queries))


def test_summary_uses_median_and_inclusive_interquartile_range():
    rows = []
    for value in (7, 1, 3, 2, 6, 4, 5):
        rows.append(dict(n_train=10, n_validation=5, n_features=2, method="coarse",
                         n_candidates_fitted=1, n_candidates_validated=0, selected_complexity=2,
                         selected_observed_states=2, selected_features="previous_tool_type",
                         **{field: value for field in benchmark.TIME_FIELDS}))
    result = benchmark.summarize_runtime(rows)[0]
    assert result["n_repeats"] == 7
    for field in benchmark.TIME_FIELDS:
        assert result[f"{field}_median"] == 4
        assert result[f"{field}_q1"] == 2.5
        assert result[f"{field}_q3"] == 5.5
        assert result[f"{field}_iqr"] == 3


def test_tiny_run_discards_warmup_and_has_deterministic_selection(tmp_path):
    protocol = json.loads(benchmark.DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    protocol["runtime"].update(cases=[[12, 8, 2]], warmup_rounds=1,
                               measured_rounds=2, prediction_queries=3)
    result = benchmark.run_benchmark(tmp_path, protocol)
    with (tmp_path / "runtime_raw.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert result["measured_run_count"] == 10 and result["case_count"] == 1
    assert len(rows) == 10 and {row["round"] for row in rows} == {"0", "1"}
    for method in benchmark.METHODS:
        selected = [row for row in rows if row["method"] == method]
        assert len({row["selected_features"] for row in selected}) == 1
    assert json.loads((tmp_path / "protocol.json").read_text(encoding="utf-8")) == protocol
    assert "src/pawm/candidate_expansion.py" in result["source_sha256"]
    assert "hostname" not in result
    assert (tmp_path / "runtime_summary.csv").is_file()


def test_invalid_method_is_rejected():
    train, validation, queries = data()
    with pytest.raises(ValueError, match="supported"):
        benchmark.benchmark_method("unknown", train, validation, queries, FEATURE_NAMES, COEFFICIENTS)
