"""
Episode grader: composite score in [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GraderInputs:
    survival_rate: float
    triage_accuracy: float
    avg_wait_time: float
    resource_utilization: float
    fairness_score: float


def episode_grade(g: GraderInputs) -> float:
    """
    score =
        0.4 * survival_rate +
        0.2 * triage_accuracy +
        0.2 * (1 / avg_wait_time) +
        0.1 * resource_utilization +
        0.1 * fairness_score

    Uses 1/(1+avg_wait_time) for the wait term to avoid division by zero and
    keep the contribution bounded; scaled to [0,1] via * (1 + typical_scale).
    Here we map wait term to [0,1] with 1/(1+avg_wait) which is already in (0,1].
    """
    surv = _clamp01(g.survival_rate)
    acc = _clamp01(g.triage_accuracy)
    wait_term = 1.0 / (1.0 + max(0.0, g.avg_wait_time))
    util = _clamp01(g.resource_utilization)
    fair = _clamp01(g.fairness_score)

    raw = (
        0.4 * surv
        + 0.2 * acc
        + 0.2 * wait_term
        + 0.1 * util
        + 0.1 * fair
    )
    return _clamp01(raw)


grade_episode = episode_grade


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))
