from dataclasses import replace
import csv
import json

import pytest

from pawm import regularization_experiment as experiment


def test_generation_is_reproducible_nested_and_split_disjoint():
    small = experiment.generate_examples("interaction", 10, 7, "train")
    large = experiment.generate_examples("interaction", 20, 7, "train")
    validation = experiment.generate_examples("interaction", 10, 7, "validation")
    test = experiment.generate_examples("interaction", 10, 7, "test")
    assert small == large[:10]
    assert small == experiment.generate_examples("interaction", 10, 7, "train")
    groups = [{row.trace_id for row in rows} for rows in (small, validation, test)]
    assert all(groups[i].isdisjoint(groups[j]) for i in range(3) for j in range(i + 1, 3))
    # The available-feature setting changes only the candidate bank, not the data.
    assert experiment.features_for_noise(0) == experiment.FEATURE_NAMES[:2]
    assert experiment.features_for_noise(3) == experiment.FEATURE_NAMES
    assert all(row.step_index == 0 and row.history == () for row in small)


@pytest.mark.parametrize("x1,x2", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_known_conditional_probabilities(x1, x2):
    assert experiment.true_action_probability("single_signal", x1, x2) == (0.9 if x1 else 0.1)
    assert experiment.true_action_probability("interaction", x1, x2) == (0.9 if x1 ^ x2 else 0.1)


def test_all_context_bits_are_drawn_before_independent_label_noise(monkeypatch):
    calls = []

    class ContextStream:
        def __init__(self):
            self.bits = iter([1, 0, 1, 0, 1])

        def getrandbits(self, count):
            assert count == 1
            calls.append("context")
            return next(self.bits)

    class FlipStream:
        def random(self):
            calls.append("flip")
            return 0.0

    streams = {"context": ContextStream(), "label_flip": FlipStream()}
    monkeypatch.setattr(experiment, "_random_stream", lambda scenario, seed, split, stream: streams[stream])
    row = experiment.generate_examples("interaction", 1, 0, "train")[0]
    assert calls == ["context"] * 5 + ["flip"]
    assert row.action == "action_0"  # (1 XOR 0) flipped once
    assert row.state.previous_tool_type == "tool_1"
    assert row.state.evidence_flag == "evidence_0"
    assert row.state.current_phase == "phase_1"


def _read_metrics(directory):
    with (directory / "metrics.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_pilot_smoke_and_test_labels_cannot_select_models(tmp_path, monkeypatch):
    settings = dict(sample_sizes=(12,), seeds=(2,), noise_counts=(0, 3), validation_size=13, test_size=17)
    first = tmp_path / "first"
    protocol = experiment.run_pilot(first, **settings)
    rows = _read_metrics(first)
    assert len(rows) == 2 * 2 * 4
    assert {row["method"] for row in rows} == set(experiment.METHODS)
    assert protocol["condition_count"] == 4
    assert protocol["candidate_counts"] == {"0": 4, "3": 32}
    assert protocol["objective"] == "mean training NLL + coefficient * complexity / n_train"
    assert all(len(value) == 64 for value in protocol["source_sha256"].values())
    assert json.loads((first / "protocol.json").read_text()) == protocol
    # Rerun with every held-out target flipped; learned choices must be identical.
    generate = experiment.generate_examples

    def with_flipped_test(scenario, n_examples, seed, split, flip_probability=0.1):
        values = generate(scenario, n_examples, seed, split, flip_probability)
        if split == "test":
            return [replace(row, action="action_1" if row.action == "action_0" else "action_0") for row in values]
        return values

    monkeypatch.setattr(experiment, "generate_examples", with_flipped_test)
    second = tmp_path / "second"
    experiment.run_pilot(second, **settings)
    second_rows = _read_metrics(second)
    selected_fields = ("scenario", "noise_bits", "n_train", "seed", "method", "features", "complexity", "coefficient", "train_nll", "validation_nll")
    assert [[row[key] for key in selected_fields] for row in rows] == [
        [row[key] for key in selected_fields] for row in second_rows
    ]
    assert any(a["test_accuracy"] != b["test_accuracy"] for a, b in zip(rows, second_rows))


def test_pilot_reuses_paired_data_and_writes_reproducible_outputs(tmp_path, monkeypatch):
    observed = {}
    fit = experiment.fit_candidates

    def record_inputs(train, validation, features, domains, labels, alpha):
        scenario = train[0].trace_id.split("/")[0]
        key = (scenario, len(features) - 2, len(train))
        observed[key] = (list(train), list(validation))
        return fit(train, validation, features, domains, labels, alpha=alpha)

    monkeypatch.setattr(experiment, "fit_candidates", record_inputs)
    settings = dict(sample_sizes=(6, 9), seeds=(0,), noise_counts=(0, 3), validation_size=5, test_size=7)
    first, second = tmp_path / "a", tmp_path / "b"
    experiment.run_pilot(first, **settings)
    for scenario in experiment.SCENARIOS:
        for n_train in (6, 9):
            assert observed[(scenario, 0, n_train)] == observed[(scenario, 3, n_train)]
        assert observed[(scenario, 0, 6)][0] == observed[(scenario, 0, 9)][0][:6]
    experiment.run_pilot(second, **settings)
    for filename in ("protocol.json", "metrics.csv", "candidate_metrics.csv", "penalty_path.csv", "summary.csv", "paired_differences.csv"):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()
