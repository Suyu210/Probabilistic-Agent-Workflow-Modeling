"""Paired training-label corruption and exact frozen-model input-noise risk."""

from __future__ import annotations

import hashlib
import random
from dataclasses import replace

from .expansion_experiment import binary_entropy, exact_risks
from .regularization_experiment import LABELS, SCENARIOS
from .schema import Example


def corrupt_training_labels(
    examples: list[Example], scenario: str, seed: int, probability: float,
) -> list[Example]:
    """Independently flip recorded binary actions without changing contexts.

    Rate and sample size are absent from the stream key: the same ordered
    training sample uses common uniforms across rates and nested prefixes.
    The dedicated stream is separate from feature, outcome and validation RNGs.
    """
    if scenario not in SCENARIOS:
        raise ValueError("unsupported scenario")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not 0 <= probability <= 1:
        raise ValueError("probability must lie in [0, 1]")
    if any(example.action not in LABELS for example in examples):
        raise ValueError("training actions must belong to the binary catalog")
    digest = hashlib.sha256(
        f"robustness|{scenario}|{seed}|training_label_corruption".encode()
    ).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    result = []
    for example in examples:
        flip = rng.random() < probability
        action = LABELS[1 - LABELS.index(example.action)] if flip else example.action
        result.append(replace(example, action=action))
    return result


def effective_flip_probability(
    scenario: str, input_flip_probability: float, base_flip_probability: float = 0.1,
) -> float:
    """Conditional action noise after independent symmetric signal channels.

    Uniform latent signal bits remain uniform after corruption. A single signal
    changes with probability rho; XOR changes when exactly one input flips.
    """
    if scenario not in SCENARIOS:
        raise ValueError("unsupported scenario")
    if not 0 <= input_flip_probability < 0.5:
        raise ValueError("input_flip_probability must lie in [0, 0.5)")
    if not 0 <= base_flip_probability < 0.5:
        raise ValueError("base_flip_probability must lie in [0, 0.5)")
    rho, base = input_flip_probability, base_flip_probability
    channel_flip = rho if scenario == "single_signal" else 2 * rho * (1 - rho)
    return base + (1 - 2 * base) * channel_flip


def exact_corrupted_risk(
    model, scenario: str, input_flip_probability: float, base_flip_probability: float = 0.1,
) -> dict[str, float]:
    """Evaluate a frozen model against latent actions after observed-input noise.

    The excess is relative to the noisy-observation Bayes risk, not the clean
    entropy. No fitting, selection or training-label corruption occurs here.
    """
    probability = effective_flip_probability(scenario, input_flip_probability, base_flip_probability)
    risk = exact_risks(model, scenario, probability, shift_probability=0.5)["risk_iid"]
    bayes = binary_entropy(probability)
    return {"risk": risk, "excess_risk": risk - bayes, "bayes_risk": bayes}
