import csv
import json

import pytest

from pawm import tradeoff_experiment as study


def protocol():
    p = json.loads(study.DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    p.update(sample_sizes=[15], validation_size=6, seeds=[500, 501])
    p["bootstrap"]["resamples"] = 30
    return p


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_small_study_counts_reproducibility_budget_and_no_overwrite(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    meta = study.run_study(first, protocol())
    study.run_study(second, protocol())
    assert meta["fitted_condition_count"] == 8
    expected = dict(metrics=64, summary=32, paired_differences=112, comparison=56,
        mixture_metrics=320, mixture_summary=160, mixture_paired_differences=560,
        mixture_comparison=280, path_diagnostics=8)
    for name, count in expected.items():
        assert len(read(first / f"{name}.csv")) == count
    for item in first.iterdir():
        assert item.read_bytes() == (second / item.name).read_bytes()
    rows = read(first / "metrics.csv")
    key = lambda r: tuple(r[k] for k in (*study.CONDITION, "seed"))
    for budget in (r for r in rows if r["method"] == "budget"):
        path = [r for r in rows if key(r) == key(budget) and r["method"].startswith("beta_")]
        feasible = [r for r in path if float(r["validation_clean_cost"]) <= 0.01]
        assert float(budget["beta"]) == max(float(r["beta"]) for r in feasible)
        selected = next(r for r in path if r["beta"] == budget["beta"])
        for field in (*study.RISK_FIELDS, "shrinkage", "features"):
            assert selected[field] == budget[field]
    with pytest.raises(FileExistsError):
        study.run_study(first, protocol())


def test_gamma_changes_evaluation_only_and_uses_correct_mixture_floor(tmp_path):
    study.run_study(tmp_path, protocol())
    raw = read(tmp_path / "metrics.csv")
    mixed = read(tmp_path / "mixture_metrics.csv")
    key = lambda r: tuple(r[k] for k in (*study.CONDITION, "seed", "method"))
    index = {key(r): r for r in raw}
    for row in mixed:
        base = index[key(row)]
        gamma = float(row["gamma"])
        assert row["beta"] == base["beta"] and row["shrinkage"] == base["shrinkage"]
        expected = (1 - gamma) * float(base["risk_clean"]) + gamma * float(base["risk_reference"])
        delta = 0.2 if row["scenario"] == "single_signal" else 0.32
        assert float(row["risk"]) == pytest.approx(expected)
        assert float(row["bayes_risk"]) == pytest.approx(study.binary_entropy(0.1 + 0.8 * gamma * delta))
        assert float(row["excess_risk"]) >= -1e-12


def test_population_changes_cannot_change_path_or_budget(tmp_path, monkeypatch):
    p = protocol()
    p.update(scenarios=["interaction"], seeds=[500])
    study.run_study(tmp_path / "real", p)
    monkeypatch.setattr(study, "exact_corrupted_risk", lambda model, scenario, rho, *args: {"risk": 9 + rho})
    study.run_study(tmp_path / "changed", p)
    fields = ("method", "beta", "shrinkage", "features", "validation_clean", "validation_reference")
    choices = lambda d: [tuple(r[f] for f in fields) for r in read(d / "metrics.csv")]
    assert choices(tmp_path / "real") == choices(tmp_path / "changed")


def test_pairing_uses_same_seed_and_gamma():
    rows = [dict(scenario="single_signal", n_train=100, eta=0.0, seed=seed, gamma=gamma,
        method=method, shrinkage=0.1, risk=seed + gamma + offset, excess_risk=seed + gamma + offset - 0.2)
        for seed in (1, 2) for gamma in (0.0, 0.5)
        for method, offset in (("beta_0", 0.1), ("beta_0.5", 0.2), ("unshrunk", 0.3))]
    _, paired, comparison = study.summarize(rows, protocol(), mixture=True)
    for row in paired + comparison:
        offset = {"beta_0": 0.1, "beta_0.5": 0.2, "unshrunk": 0.3}
        field = "risk_difference_mean" if "n_replicates" in row else "risk_difference"
        assert row[field] == pytest.approx(offset[row["method"]] - offset[row["control"]])


def test_protocol_frozen_grid_and_fresh_seeds():
    p = json.loads(study.DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    assert p["seeds"] == list(range(500, 530))
    study._validate_protocol(p)
    p["beta_grid"] = [0.0, 0.5, 1.0]
    with pytest.raises(ValueError, match="frozen"):
        study._validate_protocol(p)
