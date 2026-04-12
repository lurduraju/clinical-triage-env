"""
Waiting-time accrual, severity deterioration, and death handling.
"""

from __future__ import annotations

from typing import List, Tuple

import random

from models import Patient


def apply_waiting_and_deterioration(
    patients: List[Patient],
    *,
    deterioration_scale: float,
    death_threshold: float,
    rng: random.Random,
) -> Tuple[List[Patient], int, float, List[float]]:
    """
    Advance one clock tick: waiting_time++, severity += rate * scale.

    Returns (alive_patients, death_count, severity_increment_sum, waits_at_death).
    """
    alive: List[Patient] = []
    deaths = 0
    delta_sum = 0.0
    death_waits: List[float] = []
    for p in patients:
        new_wait = p.waiting_time + 1
        inc = p.deterioration_rate * deterioration_scale * (0.92 + 0.16 * rng.random())
        new_sev = min(1.0, p.severity_score + inc)
        delta_sum += inc
        if new_sev >= death_threshold:
            deaths += 1
            death_waits.append(float(new_wait))
            continue
        alive.append(
            p.model_copy(
                update={
                    "waiting_time": new_wait,
                    "severity_score": new_sev,
                }
            )
        )
    return alive, deaths, delta_sum, death_waits
