"""Work accounting and phase boundaries without machine-dependent speed tests."""

import csv
import json

import pytest

from pawm import tradeoff_benchmark as benchmark
from pawm.confidence_regularization import build_confidence_cache, solve_shrinkage
from pawm.regularization_experiment import COEFFICIENTS, generate_examples


def data():
    return (generate_examples("interaction", 25, 2000, "tradeoff_train"),
            generate_examples("interaction", 9, 2000, "tradeoff_validation"))


@pytest.mark.parametrize("method", benchmark.METHODS)
def test_each_method_fits_one_bank_and_cache_counts_and_predictors_match(method, monkeypatch):
    train, validation = data()
    calls = {"fit": 0, "shared_cache": 0, "old_cache": 0, "path_solve": 0, "old_solve": 0}
    for name, field in (("fit_training_candidates", "fit"), ("build_path_cache", "shared_cache"),
                        ("build_confidence_cache", "old_cache"), ("solve_confidence_path", "path_solve"),
                        ("solve_shrinkage", "old_solve")):
        original = getattr(benchmark, name)

        def record(*args, _original=original, _field=field, **kwargs):
            calls[_field] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(benchmark, name, record)
    selected, row = benchmark.benchmark_method(method, train, validation, COEFFICIENTS)
    assert calls["fit"] == row["n_base_fits"] == 1
    assert row["n_candidates_fitted"] == 32
    expected_shared = int(method in ("single_beta", "beta_path"))
    expected_naive = 6 if method == "naive_beta_path" else 0
    assert calls["shared_cache"] == calls["path_solve"] == expected_shared
    assert calls["old_cache"] == calls["old_solve"] == expected_naive
    expected_entries = {"original_state": 0, "single_beta": 36, "beta_path": 36, "naive_beta_path": 189}
    assert row["cache_entries_built"] == expected_entries[method]
    assert row["cache_build_count"] == expected_shared + expected_naive
    assert row["n_beta_solutions"] == {"original_state": 0, "single_beta": 1, "beta_path": 6, "naive_beta_path": 6}[method]
    betas, shrinkages, objectives = (json.loads(row[field]) for field in ("beta_values", "shrinkages", "objectives"))
    for beta, shrinkage, objective in zip(betas, shrinkages, objectives):
        old = solve_shrinkage(build_confidence_cache(selected.model, validation, beta, 0.2), 2)
        assert shrinkage == pytest.approx(old.shrinkage, abs=1e-6)
        assert objective == pytest.approx(old.objective, abs=1e-12)
    assert all(row[field] >= 0 for field in benchmark.TIME_FIELDS)
    assert row["total_ms"] == pytest.approx(sum(row[field] for field in ("base_ms", "cache_ms", "solve_ms", "dispatch_ms")))
    assert row["calibration_ms"] == pytest.approx(row["total_ms"] - row["base_ms"])


def test_shared_and_naive_paths_keep_the_same_selected_state():
    train, validation = data()
    results = {method: benchmark.benchmark_method(method, train, validation, COEFFICIENTS)
               for method in benchmark.METHODS}
    first = results["original_state"][0]
    for candidate, _ in results.values():
        assert candidate.features == first.features
        assert candidate.model.counts_by_state == first.model.counts_by_state
    assert json.loads(results["beta_path"][1]["shrinkages"]) == pytest.approx(
        json.loads(results["naive_beta_path"][1]["shrinkages"]), abs=1e-6)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_tiny_matrix_has_unique_randomized_rows_saved_provenance_and_overwrite_protection(tmp_path):
    protocol = json.loads(benchmark.DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    protocol["runtime"].update(sample_sizes=[12], validation_size=8, warmup_rounds=1, measured_rounds=2)
    metadata = benchmark.run_benchmark(tmp_path, protocol)
    rows = read_csv(tmp_path / "runtime_raw.csv")
    assert metadata["measured_run_count"] == len(rows) == 8
    assert metadata["warmup_run_count"] == 4
    assert len({(r["n_train"], r["n_validation"], r["round"], r["method"]) for r in rows}) == 8
    assert {r["round"] for r in rows} == {"0", "1"}
    for round_index in ("0", "1"):
        group = [r for r in rows if r["round"] == round_index]
        assert {r["order_position"] for r in group} == {"0", "1", "2", "3"}
    assert len(read_csv(tmp_path / "runtime_summary.csv")) == 4
    assert json.loads((tmp_path / "protocol.json").read_text()) == protocol
    assert len(metadata["source_sha256"]) == 9
    assert metadata["source_hash_normalization"].endswith("normalized to LF")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    with pytest.raises(FileExistsError, match="preserve prior"):
        benchmark.run_benchmark(tmp_path, protocol)
    assert before == {path.name: path.read_bytes() for path in tmp_path.iterdir()}


def test_summary_aggregates_actual_combined_time_not_sum_of_phase_medians():
    train, validation = data()
    _, template = benchmark.benchmark_method("beta_path", train, validation, COEFFICIENTS)
    rows = []
    for cache, solve in ((1, 3), (2, 1), (3, 2)):
        row = dict(template, n_train=25, n_validation=9)
        row.update(base_ms=10, cache_ms=cache, solve_ms=solve, calibration_ms=cache + solve,
                   dispatch_ms=0, total_ms=10 + cache + solve)
        rows.append(row)
    summary = benchmark.summarize_runtime(rows)[0]
    assert summary["total_ms_median"] == 14
    assert summary["calibration_ms_median"] == 4
    assert summary["calibration_ms_q1"] == 3.5
    assert summary["calibration_ms_q3"] == 4.5
    # A separate anti-correlated sample distinguishes median(sum) from sum(medians).
    for row, cache, solve in zip(rows, (1, 2, 9), (9, 2, 1)):
        row.update(cache_ms=cache, solve_ms=solve, calibration_ms=cache + solve, total_ms=10 + cache + solve)
    summary = benchmark.summarize_runtime(rows)[0]
    assert summary["calibration_ms_median"] == 10
    assert summary["cache_ms_median"] + summary["solve_ms_median"] == 4


def test_unknown_method_rejected():
    train, validation = data()
    with pytest.raises(ValueError, match="supported"):
        benchmark.benchmark_method("other", train, validation, COEFFICIENTS)
