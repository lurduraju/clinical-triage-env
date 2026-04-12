"""Stochastic patient generation for triage tasks."""

from __future__ import annotations

import random
from typing import List

from models import Patient

from .tasks import TaskConfig


def sample_patient(
    rng: random.Random,
    patient_id: int,
    arrival_time: int,
    cfg: TaskConfig,
) -> Patient:
    sev = min(1.0, max(0.0, rng.betavariate(cfg.severity_beta_a, cfg.severity_beta_b)))
    unc = rng.uniform(0.0, cfg.uncertainty_max)
    needs_icu = sev > 0.68 and rng.random() < 0.42
    age = int(rng.triangular(18, 92, 52))
    condition = rng.choice(
        [
            "chest_pain_undifferentiated",
            "sepsis_suspected",
            "respiratory_distress",
            "stroke_alert",
            "polytrauma",
            "abdominal_pain",
            "syncope",
        ]
    )
    det = rng.lognormvariate(mu=-3.1, sigma=0.34)
    return Patient(
        id=patient_id,
        severity_score=sev,
        waiting_time=0,
        condition=condition,
        age=age,
        deterioration_rate=float(min(0.25, max(0.002, det))),
        needs_ICU=needs_icu,
        uncertainty_level=unc,
        arrival_time=arrival_time,
    )


def sample_initial_cohort(
    rng: random.Random,
    size: int,
    start_time: int,
    cfg: TaskConfig,
) -> tuple[List[Patient], int]:
    patients = [sample_patient(rng, i, start_time, cfg) for i in range(size)]
    return patients, size
