import csv
import json
from collections import defaultdict

import pytest

from pawm import robustness_experiment as study


def tiny_protocol():
    protocol = json.loads(study.DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    protocol.update(sample_sizes=[10, 20], validation_size=5, seeds=[300, 301],
                    training_label_corruption=[0.0, 0.2], deployment_signal_corruption=[0.0, 0.2])
    protocol["bootstrap"]["resamples"] = 50
    return protocol


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_tiny_study_is_deterministic_and_records_all_conditions(tmp_path):
    protocol = tiny_protocol()
    first, second = tmp_path / "first", tmp_path / "second"
    metadata = study.run_study(first, protocol)
    study.run_study(second, protocol)
    assert metadata["fitted_condition_count"] == 16
    assert metadata["evaluated_condition_count"] == 32
    assert metadata["metrics_row_count"] == 160
    for name, count in {"metrics": 160, "summary": 80, "comparison": 32, "paired_differences": 64}.items():
        assert len(read_csv(first / f"{name}.csv")) == count
    assert json.loads((first / "protocol.json").read_text()) == protocol
    assert len(metadata["source_sha256"]) == 10
    assert all(len(digest) == 64 for digest in metadata["source_sha256"].values())
    assert all(not name.startswith(("C:", "/")) for name in metadata["source_sha256"])
    for artifact in first.iterdir():
        assert artifact.read_bytes() == (second / artifact.name).read_bytes()
    assert {row["comparison"] for row in read_csv(first / "comparison.csv")} == {
        "regularized_minus_fine", "regularized_minus_validation_only"}


def test_rho_keeps_choices_fixed_and_degradations_use_correct_paired_baselines(tmp_path):
    study.run_study(tmp_path, tiny_protocol())
    rows = read_csv(tmp_path / "metrics.csv")
    groups = defaultdict(list)
    index = {(r["scenario"], r["n_train"], r["seed"], r["method"], r["eta"], r["rho"]): r for r in rows}
    for key, row in index.items():
        groups[key[:-1]].append(row)
        train_baseline = index[key[:4] + ("0.0", key[-1])]
        input_baseline = index[key[:5] + ("0.0",)]
        assert float(row["train_degradation"]) == pytest.approx(float(row["risk"]) - float(train_baseline["risk"]))
        assert float(row["input_degradation"]) == pytest.approx(float(row["risk"]) - float(input_baseline["risk"]))
        assert float(row["excess_risk"]) == pytest.approx(float(row["risk"]) - float(row["bayes_risk"]))
    for group in groups.values():
        assert len({(r["features"], r["complexity"], r["validation_nll"]) for r in group}) == 1
    for row in read_csv(tmp_path / "paired_differences.csv"):
        assert float(row["risk_difference"]) == pytest.approx(float(row["excess_risk_difference"]))


def test_degradation_join_distinguishes_noise_sources_without_mutating_input():
    rows = [dict(scenario="single_signal", n_train=100, seed=300, method="regularized",
                 eta=eta, rho=rho, risk=risk)
            for eta, rho, risk in ((0.0, 0.0, 1.0), (0.0, 0.2, 1.3),
                                  (0.2, 0.0, 1.1), (0.2, 0.2, 1.6))]
    augmented = study.add_paired_degradations(rows)
    assert augmented[-1]["train_degradation"] == pytest.approx(0.3)
    assert augmented[-1]["input_degradation"] == pytest.approx(0.5)
    assert all("train_degradation" not in row for row in rows)
    with pytest.raises(ValueError, match="unique"):
        study.add_paired_degradations(rows + rows[:1])


def test_population_risk_changes_cannot_affect_features_or_validation_scores(tmp_path, monkeypatch):
    protocol = tiny_protocol()
    study.run_study(tmp_path / "real", protocol)
    monkeypatch.setattr(study, "exact_corrupted_risk", lambda model, scenario, rho, *args:
                        dict(risk=2 + len(model.features) + rho,
                             excess_risk=1 + len(model.features) + rho, bayes_risk=1))
    study.run_study(tmp_path / "altered", protocol)
    fields = ("scenario", "n_train", "seed", "eta", "rho", "method", "features", "validation_nll")
    choices = lambda path: [tuple(r[f] for f in fields) for r in read_csv(path / "metrics.csv")]
    assert choices(tmp_path / "real") == choices(tmp_path / "altered")


def test_summary_p90_and_degradation_differences_are_calculated_within_cell():
    metrics = []
    for seed in (0, 1):
        for method, offset in (("regularized", 0), ("fine", 0.2), ("validation_only", 0.1)):
            row = dict(scenario="single_signal", n_train=100, eta=0.2, rho=0.1, seed=seed,
                       method=method, risk=1 + seed + offset, excess_risk=0.5 + seed + offset,
                       bayes_risk=0.5, train_degradation=0.1 + offset,
                       input_degradation=0.2 + offset, complexity=2, observed_states=2,
                       shortlist_size=1, validation_nll=0.4, essential_retained=1,
                       exact_feature_recovery=1)
            metrics.append(row)
    summary, paired, comparison = study.summarize_results(metrics, tiny_protocol())
    regularized = next(row for row in summary if row["method"] == "regularized")
    assert regularized["risk_mean"] == pytest.approx(1.5)
    assert regularized["risk_p90"] == pytest.approx(1.9)
    for row in comparison:
        difference = -0.2 if row["comparison"].endswith("fine") else -0.1
        assert row["risk_difference_mean"] == pytest.approx(difference)
        assert row["train_degradation_difference_mean"] == pytest.approx(difference)
        assert row["input_degradation_difference_ci95_low"] == pytest.approx(difference)
        assert row["input_degradation_difference_ci95_high"] == pytest.approx(difference)


def test_frozen_protocol_uses_fresh_seeds_and_clean_baselines():
    protocol = json.loads(study.DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    assert protocol["seeds"] == list(range(300, 330))
    assert protocol["sample_sizes"] == [100, 1000]
    assert protocol["training_label_corruption"] == [0.0, 0.1, 0.2]
    assert protocol["deployment_signal_corruption"] == [0.0, 0.1, 0.2]
    assert protocol["bootstrap"]["seed"] == 20261008
    study._validate_protocol(protocol)
    protocol["training_label_corruption"] = [0.1, 0.2]
    with pytest.raises(ValueError, match="baseline zero"):
        study._validate_protocol(protocol)
