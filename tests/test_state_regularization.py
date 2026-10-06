from dataclasses import replace
import math

import pytest

from pawm.schema import Example, State
from pawm.state_regularization import (
    CandidateFit,
    ProjectedStateModel,
    choose_penalized,
    choose_regularization,
    choose_validation,
    evaluate_model,
    fit_candidates,
)


DOMAINS = {"task_type": ("a", "b", "c"), "error_flag": ("ok", "error")}
LABELS = ["left", "right"]


def example(action="left", task="a", error="ok"):
    return Example("trace", 0, State(task, "phase", "prev", error, "no", "high"), action, True, 0, 0)


def test_known_counts_give_exact_add_one_probabilities_and_natural_log_loss():
    model = ProjectedStateModel(("task_type",), DOMAINS, LABELS)
    model.fit([example(), example(), example("right")])
    assert model.predict_proba(example()) == {"left": 3 / 5, "right": 2 / 5}
    score = evaluate_model(model, [example(), example("right")])
    assert score["nll"] == pytest.approx(-(math.log(3 / 5) + math.log(2 / 5)) / 2)
    assert score["accuracy"] == 0.5


def test_unseen_state_is_uniform_even_with_strong_global_imbalance():
    model = ProjectedStateModel(("task_type",), DOMAINS, LABELS)
    model.fit([example()] * 20)
    assert model.predict_proba(example(task="b")) == {"left": 0.5, "right": 0.5}


def test_only_selected_fields_influence_prediction():
    model = ProjectedStateModel(("task_type",), DOMAINS, LABELS)
    model.fit([example(), example(), example("right", task="b")])
    changed = replace(example(), state=replace(example().state, current_phase="new", error_flag="error"))
    assert model.predict_proba(changed) == model.predict_proba(example())


def test_complexity_counts_full_cartesian_space_and_does_not_change_after_fit():
    model = ProjectedStateModel(("task_type", "error_flag"), DOMAINS, LABELS)
    assert model.complexity == 6
    model.fit([example()])
    assert len(model.counts_by_state) == 1
    assert model.complexity == 6
    global_model = ProjectedStateModel((), DOMAINS, ["left", "right", "wait"])
    assert global_model.complexity == 2


def test_empty_projection_is_global_and_refit_replaces_old_counts():
    model = ProjectedStateModel((), DOMAINS, LABELS)
    model.fit([example()] * 10)
    model.fit([example("right", task="b")])
    assert model.predict_proba(example()) == {"left": 1 / 3, "right": 2 / 3}


@pytest.mark.parametrize("alpha", [0, -1, float("nan"), float("inf")])
def test_invalid_smoothing_is_rejected(alpha):
    with pytest.raises(ValueError, match="alpha"):
        ProjectedStateModel((), DOMAINS, LABELS, alpha)


@pytest.mark.parametrize("features,domains,labels", [
    (("task_type",), {"task_type": ()}, LABELS),
    (("task_type",), {"task_type": ("a", "a")}, LABELS),
    (("unknown",), {"unknown": ("a",)}, LABELS),
    (("task_type",), {}, LABELS),
    (("task_type", "task_type"), DOMAINS, LABELS),
    ((), DOMAINS, []),
    ((), DOMAINS, ["left", "left"]),
])
def test_invalid_predeclared_catalog_is_rejected(features, domains, labels):
    with pytest.raises(ValueError):
        ProjectedStateModel(features, domains, labels)


def test_unknown_observations_do_not_expand_the_model_catalog():
    model = ProjectedStateModel(("task_type",), DOMAINS, LABELS)
    with pytest.raises(ValueError, match="action"):
        model.fit([example("unknown")])
    with pytest.raises(ValueError, match="domain"):
        model.fit([example(task="unknown")])
    with pytest.raises(ValueError, match="domain"):
        model.predict_proba(example(task="unknown"))
    with pytest.raises(ValueError, match="action"):
        evaluate_model(model, [example("unknown")])
    assert model.labels == LABELS
    assert model.complexity == 3


def test_all_subsets_are_fitted_deterministically_and_validation_is_not_training():
    train = [example()] * 4
    validation = [example("right")]
    fits = fit_candidates(train, validation, ["task_type", "error_flag"], DOMAINS, LABELS)
    assert [fit.features for fit in fits] == [(), ("error_flag",), ("task_type",), ("error_flag", "task_type")]
    for fit in fits:
        assert fit.model.predict_proba(example()) == {"left": 5 / 6, "right": 1 / 6}
        assert fit.train_nll == pytest.approx(-math.log(5 / 6))
        assert fit.validation_nll == pytest.approx(-math.log(1 / 6))


def test_penalty_can_switch_to_simpler_model_and_validation_selects_coefficient():
    model = ProjectedStateModel((), DOMAINS, LABELS)
    coarse = CandidateFit((), 1, model, train_nll=0.7, validation_nll=0.5)
    fine = CandidateFit(("task_type",), 3, model, train_nll=0.3, validation_nll=0.9)
    candidates = [fine, coarse]
    assert choose_penalized(candidates, coefficient=0, n_train=10) is fine
    assert choose_penalized(candidates, coefficient=3, n_train=10) is coarse
    selected, coefficient = choose_regularization(candidates, [0, 3, 5], n_train=10)
    assert selected is coarse
    assert coefficient == 3
    assert choose_validation(candidates) is coarse


def test_equal_losses_prefer_lower_complexity_then_feature_names():
    model = ProjectedStateModel((), DOMAINS, LABELS)
    coarse = CandidateFit((), 1, model, 0.5, 0.6)
    fine = CandidateFit(("task_type",), 3, model, 0.5, 0.6)
    assert choose_penalized([fine, coarse], 0, 10) is coarse
    assert choose_validation([fine, coarse]) is coarse
    other = CandidateFit(("error_flag",), 3, model, 0.5, 0.6)
    assert choose_penalized([fine, other], 0, 10) is other
    assert choose_validation([fine, other]) is other


def test_empty_evaluation_and_selection_are_rejected():
    model = ProjectedStateModel((), DOMAINS, LABELS)
    with pytest.raises(ValueError):
        evaluate_model(model, [])
    with pytest.raises(ValueError):
        fit_candidates([], [example()], [], DOMAINS, LABELS)
    with pytest.raises(ValueError):
        choose_penalized([], 1, 10)
    with pytest.raises(ValueError):
        choose_regularization([], [], 10)
