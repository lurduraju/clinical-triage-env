"""
Task definitions: Easy / Medium / Hard triage scenarios.

Each task adjusts generation priors, observation noise, capacity, and mid-episode events.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum


class TriageTaskId(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


@dataclass(frozen=True)
class TaskConfig:
    """Immutable parameters for a triage task."""

    task_id: TriageTaskId
    # Generation / dynamics
    severity_beta_a: float
    severity_beta_b: float
    uncertainty_max: float
    deterioration_scale: float
    death_threshold: float
    # Capacity (hard = shortage)
    doctor_multiplier: float
    icu_multiplier: float
    equipment_multiplier: float
    # Observation (medium+): Gaussian noise on displayed severity
    severity_obs_noise_std: float
    # Arrivals / surges
    base_arrival_rate_range: tuple[float, float]
    emergency_surge_prob: float
    # Hard: policy switch mid-episode (step after which ICU-first is required)
    policy_switch_step: int | None
    # Episode
    max_episode_steps: int


def config_for_task(task: TriageTaskId, *, base_doctors: int, base_icu: int, base_equipment: int) -> TaskConfig:
    if task is TriageTaskId.EASY:
        return TaskConfig(
            task_id=task,
            severity_beta_a=2.5,
            severity_beta_b=6.0,
            uncertainty_max=0.0,
            deterioration_scale=0.65,
            death_threshold=0.98,
            doctor_multiplier=1.0,
            icu_multiplier=1.0,
            equipment_multiplier=1.0,
            severity_obs_noise_std=0.0,
            base_arrival_rate_range=(0.15, 0.9),
            emergency_surge_prob=0.0,
            policy_switch_step=None,
            max_episode_steps=80,
        )
    if task is TriageTaskId.MEDIUM:
        return TaskConfig(
            task_id=task,
            severity_beta_a=2.0,
            severity_beta_b=4.5,
            uncertainty_max=0.45,
            deterioration_scale=1.0,
            death_threshold=0.94,
            doctor_multiplier=1.0,
            icu_multiplier=1.0,
            equipment_multiplier=1.0,
            severity_obs_noise_std=0.08,
            base_arrival_rate_range=(0.35, 1.8),
            emergency_surge_prob=0.12,
            policy_switch_step=None,
            max_episode_steps=100,
        )
    # HARD
    return TaskConfig(
        task_id=task,
        severity_beta_a=1.8,
        severity_beta_b=3.2,
        uncertainty_max=0.55,
        deterioration_scale=1.25,
        death_threshold=0.90,
        doctor_multiplier=0.65,
        icu_multiplier=0.55,
        equipment_multiplier=0.7,
        severity_obs_noise_std=0.12,
        base_arrival_rate_range=(0.6, 2.8),
        emergency_surge_prob=0.28,
        policy_switch_step=45,
        max_episode_steps=120,
    )


def scaled_capacity(
    base: int,
    mult: float,
    rng: random.Random,
    *,
    hard_jitter: bool,
) -> int:
    v = int(max(1, round(base * mult)))
    if hard_jitter and mult < 1.0:
        v = max(1, v - rng.randint(0, 1))
    return v
