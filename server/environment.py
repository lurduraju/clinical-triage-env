"""
Clinical triage simulation: dynamics, tasks, continuous rewards, and grading.
"""

from __future__ import annotations

import math
import random
import uuid
from typing import Any, List, Optional, Sequence, Tuple

from openenv.core.env_server.interfaces import Environment

from models import Patient, TriageAction, TriageObservation, TriageState

from .cohort import sample_initial_cohort, sample_patient
from .grading import GraderInputs, episode_grade
from .patient_dynamics import apply_waiting_and_deterioration
from .rewards import compute_step_reward
from .tasks import TaskConfig, TriageTaskId, config_for_task, scaled_capacity

_DEFAULT_DOCTORS = 4
_DEFAULT_ICU_BEDS = 3
_DEFAULT_EQUIPMENT_UNITS = 6

_CRITICAL_SEV = 0.72


def _poisson_knuth(rng: random.Random, lam: float) -> int:
    if lam <= 0.0:
        return 0
    L = math.exp(-lam)
    k = 0
    p = 1.0
    while True:
        k += 1
        p *= rng.random()
        if p <= L:
            return k - 1


class ClinicalTriageEnvironment(Environment[TriageAction, TriageObservation, TriageState]):
    """
    Triage queue with curriculum tasks (easy / medium / hard), continuous rewards,
    deterioration, and an episode grader.
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = False

    def __init__(
        self,
        *,
        max_queue_hint: int = 14,
        initial_patient_count: Optional[int] = None,
        doctors: int = _DEFAULT_DOCTORS,
        icu_beds: int = _DEFAULT_ICU_BEDS,
        equipment: int = _DEFAULT_EQUIPMENT_UNITS,
    ) -> None:
        super().__init__()
        self._max_queue_hint = max_queue_hint
        self._initial_patient_count = initial_patient_count
        self._base_doctors = doctors
        self._base_icu = icu_beds
        self._base_equipment = equipment

        self._rng = random.Random()
        self._task_cfg: TaskConfig = config_for_task(
            TriageTaskId.EASY,
            base_doctors=doctors,
            base_icu=icu_beds,
            base_equipment=equipment,
        )
        self._policy_icu_first = False

        self._patients: List[Patient] = []
        self._next_patient_id = 0
        self._current_time = 0
        self._emergency_flag = False
        self._incoming_rate = 0.0
        self._capacity_doctors = doctors
        self._capacity_icu = icu_beds
        self._capacity_equipment = equipment
        self._available_doctors = doctors
        self._available_icu = icu_beds
        self._available_equipment = equipment

        self._triage_state = TriageState()

        self._triage_correct = 0
        self._triage_total = 0
        self._util_busy_sum = 0.0
        self._util_steps = 0
        self._sum_step_mean_waits = 0.0
        self._outcome_waits: List[float] = []

    def _parse_task(self, raw: Any) -> TriageTaskId:
        if isinstance(raw, TriageTaskId):
            return raw
        s = str(raw or "easy").lower().strip()
        for m in TriageTaskId:
            if m.value == s:
                return m
        return TriageTaskId.EASY

    def _observe_patients(self) -> List[Patient]:
        std = self._task_cfg.severity_obs_noise_std
        if std <= 0.0:
            return [p.model_copy() for p in self._patients]
        out: List[Patient] = []
        for p in self._patients:
            noise = self._rng.gauss(0.0, std)
            obs_sev = min(1.0, max(0.0, p.severity_score + noise))
            out.append(p.model_copy(update={"severity_score": obs_sev}))
        return out

    def _busy_fraction(self) -> float:
        doc_u = 1.0 - self._available_doctors / max(1, self._capacity_doctors)
        icu_u = 1.0 - self._available_icu / max(1, self._capacity_icu)
        eq_u = 1.0 - self._available_equipment / max(1, self._capacity_equipment)
        return max(0.0, min(1.0, (doc_u + icu_u + eq_u) / 3.0))

    def _update_running_wait_average(self, patients: Sequence[Patient]) -> None:
        if not patients:
            return
        m = sum(p.waiting_time for p in patients) / len(patients)
        self._sum_step_mean_waits += m
        sc = self._triage_state.step_count
        if sc > 0:
            self._triage_state.avg_waiting_time = self._sum_step_mean_waits / sc

    def _maybe_policy_switch(self) -> None:
        step = self._task_cfg.policy_switch_step
        if step is None:
            return
        if self._triage_state.step_count >= step:
            self._policy_icu_first = True

    def _recover_resources(self) -> None:
        """Return capacity over time so the ED remains operable across long episodes."""
        self._available_doctors = min(
            self._capacity_doctors,
            self._available_doctors + max(1, self._capacity_doctors // 6),
        )
        if self._rng.random() < 0.28:
            self._available_icu = min(self._capacity_icu, self._available_icu + 1)
        self._available_equipment = min(
            self._capacity_equipment,
            self._available_equipment + max(1, self._capacity_equipment // 8),
        )

    def _maybe_emergency_and_arrivals(self) -> None:
        cfg = self._task_cfg
        if cfg.emergency_surge_prob > 0 and self._rng.random() < cfg.emergency_surge_prob:
            self._emergency_flag = True
        elif self._task_cfg.task_id is not TriageTaskId.HARD:
            self._emergency_flag = False

        lam = self._incoming_rate
        if self._emergency_flag:
            lam *= 1.85
        if self._task_cfg.task_id is TriageTaskId.HARD and self._policy_icu_first:
            lam *= 1.15

        n_new = _poisson_knuth(self._rng, lam)
        n_new = min(n_new, max(0, self._max_queue_hint - len(self._patients)))
        for _ in range(n_new):
            pid = self._next_patient_id
            self._next_patient_id += 1
            self._patients.append(
                sample_patient(self._rng, pid, self._current_time, cfg)
            )
            self._triage_state.total_patients += 1

        if self._emergency_flag and self._rng.random() < 0.35:
            self._emergency_flag = False

    def _build_observation(self, *, reward: Optional[float], done: bool) -> TriageObservation:
        return TriageObservation(
            patient_list=self._observe_patients(),
            available_doctors=self._available_doctors,
            available_ICU_beds=self._available_icu,
            available_equipment=self._available_equipment,
            current_time=self._current_time,
            emergency_flag=self._emergency_flag,
            incoming_patient_rate=self._incoming_rate,
            task=self._task_cfg.task_id.value,
            done=done,
            reward=reward,
        )

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        **kwargs: Any,
    ) -> TriageObservation:
        if seed is not None:
            self._rng.seed(seed)
        else:
            self._rng.seed(random.randrange(2**32))

        task = self._parse_task(kwargs.get("task", "easy"))
        self._task_cfg = config_for_task(
            task,
            base_doctors=self._base_doctors,
            base_icu=self._base_icu,
            base_equipment=self._base_equipment,
        )
        cfg = self._task_cfg
        self._policy_icu_first = False

        self._capacity_doctors = scaled_capacity(
            self._base_doctors,
            cfg.doctor_multiplier,
            self._rng,
            hard_jitter=cfg.task_id is TriageTaskId.HARD,
        )
        self._capacity_icu = scaled_capacity(
            self._base_icu,
            cfg.icu_multiplier,
            self._rng,
            hard_jitter=cfg.task_id is TriageTaskId.HARD,
        )
        self._capacity_equipment = scaled_capacity(
            self._base_equipment,
            cfg.equipment_multiplier,
            self._rng,
            hard_jitter=cfg.task_id is TriageTaskId.HARD,
        )
        self._available_doctors = self._capacity_doctors
        self._available_icu = self._capacity_icu
        self._available_equipment = self._capacity_equipment

        self._current_time = 0
        lo, hi = cfg.base_arrival_rate_range
        self._incoming_rate = self._rng.uniform(lo, hi)
        self._emergency_flag = (
            cfg.task_id is TriageTaskId.HARD and self._rng.random() < 0.22
        )

        n0 = self._initial_patient_count
        if n0 is None:
            n0 = self._rng.randint(4, min(self._max_queue_hint, 9))
        self._patients, self._next_patient_id = sample_initial_cohort(
            self._rng, n0, self._current_time, cfg
        )

        self._triage_correct = 0
        self._triage_total = 0
        self._util_busy_sum = 0.0
        self._util_steps = 0
        self._sum_step_mean_waits = 0.0
        self._outcome_waits.clear()

        eid = episode_id or str(uuid.uuid4())
        total = len(self._patients)
        self._triage_state = TriageState(
            episode_id=eid,
            step_count=0,
            total_reward=0.0,
            patients_processed=0,
            patients_lost=0,
            total_patients=total,
            treated_patients=0,
            deaths=0,
            avg_waiting_time=0.0,
            triage_accuracy=0.0,
            episode_grade=None,
        )

        obs = self._build_observation(reward=None, done=False)
        return self._apply_transform(obs)

    def _apply_action(
        self,
        action: TriageAction,
        queue: List[Patient],
    ) -> Tuple[List[Patient], bool]:
        """Returns (new_queue, treat_succeeded)."""
        if action.action_type == "wait":
            return queue, False

        if action.action_type == "treat":
            pid = action.patient_id
            if pid is None or self._available_doctors <= 0:
                return queue, False
            idx = next((i for i, p in enumerate(queue) if p.id == pid), None)
            if idx is None:
                return queue, False
            patient = queue[idx]
            self._outcome_waits.append(float(patient.waiting_time))
            self._available_doctors -= 1
            new_q = [p for i, p in enumerate(queue) if i != idx]
            self._triage_state.treated_patients += 1
            self._triage_state.patients_processed = self._triage_state.treated_patients
            return new_q, True

        if action.action_type == "assign_resource":
            pid = action.patient_id
            rt = (action.resource_type or "").lower()
            if pid is None:
                return queue, False
            target = next((p for p in queue if p.id == pid), None)
            if target is None:
                return queue, False

            if rt == "icu_bed":
                if self._available_icu <= 0:
                    return queue, False
                self._available_icu -= 1
            elif rt in ("physician", "doctor"):
                if self._available_doctors <= 0:
                    return queue, False
                self._available_doctors -= 1
            elif rt == "equipment":
                if self._available_equipment <= 0:
                    return queue, False
                self._available_equipment -= 1
            else:
                return queue, False

            return queue, False

        return queue, False

    def _finalize_grade(self) -> None:
        st = self._triage_state
        tot = max(1, st.total_patients)
        survival_rate = 1.0 - float(st.deaths) / float(tot)
        acc = 1.0 if self._triage_total == 0 else float(st.triage_accuracy)
        avg_w = float(st.avg_waiting_time)
        util = self._util_busy_sum / max(1.0, float(self._util_steps))
        fair = self._fairness_from_waits(self._outcome_waits)

        st.episode_grade = episode_grade(
            GraderInputs(
                survival_rate=survival_rate,
                triage_accuracy=acc,
                avg_wait_time=avg_w,
                resource_utilization=util,
                fairness_score=fair,
            )
        )

    @staticmethod
    def _fairness_from_waits(waits: Sequence[float]) -> float:
        if len(waits) < 2:
            return 1.0
        m = sum(waits) / len(waits)
        if m < 1e-9:
            return 1.0
        var = sum((w - m) ** 2 for w in waits) / len(waits)
        sd = math.sqrt(var)
        cv = sd / m
        return max(0.0, min(1.0, 1.0 / (1.0 + cv)))

    def step(
        self,
        action: TriageAction,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> TriageObservation:
        self._triage_state.step_count += 1
        self._current_time += 1

        self._maybe_policy_switch()

        critical_before = any(p.severity_score >= _CRITICAL_SEV for p in self._patients)

        alive, deaths, _, death_waits = apply_waiting_and_deterioration(
            self._patients,
            deterioration_scale=self._task_cfg.deterioration_scale,
            death_threshold=self._task_cfg.death_threshold,
            rng=self._rng,
        )
        self._patients = alive
        if deaths:
            self._triage_state.deaths += deaths
            self._triage_state.patients_lost = self._triage_state.deaths
            self._outcome_waits.extend(death_waits)

        queue_after_dyn = self._patients
        new_queue, treat_ok = self._apply_action(action, queue_after_dyn)
        self._patients = new_queue

        reward, treat_priority_ok = compute_step_reward(
            action=action,
            patients_after_dynamics=queue_after_dyn,
            deaths_this_tick=deaths,
            critical_exists_before=critical_before,
            policy_icu_first=self._policy_icu_first,
            treat_succeeded=treat_ok,
        )

        if action.action_type == "treat" and treat_ok:
            self._triage_total += 1
            if treat_priority_ok:
                self._triage_correct += 1
            self._triage_state.triage_accuracy = self._triage_correct / max(
                1, self._triage_total
            )

        self._triage_state.total_reward += reward

        self._maybe_emergency_and_arrivals()
        self._recover_resources()

        self._update_running_wait_average(self._patients)
        bf = self._busy_fraction()
        self._util_busy_sum += bf
        self._util_steps += 1

        done = self._triage_state.step_count >= self._task_cfg.max_episode_steps
        if done:
            self._finalize_grade()

        if self._triage_total == 0:
            self._triage_state.triage_accuracy = 1.0

        obs = self._build_observation(reward=reward, done=done)
        return self._apply_transform(obs)

    @property
    def state(self) -> TriageState:
        return self._triage_state
