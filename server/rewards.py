"""
Per-step reward shaping (continuous scalar in observation.reward).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

from models import Patient, TriageAction

_CRITICAL_LO = 0.72
_MODERATE_LO = 0.32
_FAST_TREAT_WAIT_THRESHOLD = 3


def expected_treat_patient_id(
    patients: Sequence[Patient],
    *,
    policy_icu_first: bool,
) -> Optional[int]:
    if not patients:
        return None
    if policy_icu_first:
        icu = [p for p in patients if p.needs_ICU]
        if icu:
            return max(icu, key=lambda p: (p.severity_score, p.waiting_time)).id
    return max(patients, key=lambda p: (p.severity_score, p.waiting_time)).id


def compute_step_reward(
    *,
    action: TriageAction,
    patients_after_dynamics: Sequence[Patient],
    deaths_this_tick: int,
    critical_exists_before: bool,
    policy_icu_first: bool,
    treat_succeeded: bool,
) -> Tuple[float, bool]:
    """
    Returns (reward, treat_priority_correct).

    treat_priority_correct is meaningful when action is treat and treat_succeeded.
    """
    reward = 0.0
    priority_ok = True

    if deaths_this_tick > 0:
        reward -= 6.0 * float(deaths_this_tick)

    if action.action_type == "wait":
        if critical_exists_before:
            reward -= 10.0
        return reward, priority_ok

    if action.action_type == "treat":
        pid = action.patient_id
        if pid is None or not treat_succeeded:
            reward -= 3.0
            return reward, False

        target = next((p for p in patients_after_dynamics if p.id == pid), None)
        if target is None:
            reward -= 3.0
            return reward, False

        ideal = expected_treat_patient_id(patients_after_dynamics, policy_icu_first=policy_icu_first)
        if ideal is not None and pid != ideal:
            priority_ok = False
            reward -= 3.0

        sev = target.severity_score
        w = float(target.waiting_time)
        if sev >= _CRITICAL_LO:
            base = 10.0
            delay_pen = 2.5 * max(0.0, w - float(_FAST_TREAT_WAIT_THRESHOLD))
            reward += max(0.5, base - delay_pen)
        elif sev >= _MODERATE_LO:
            reward += max(0.5, 5.0 - 0.35 * min(w, 12.0))
        else:
            reward += max(0.2, 1.5 - 0.1 * min(w, 8.0))

        return reward, priority_ok

    if action.action_type == "assign_resource":
        rt = (action.resource_type or "").lower()
        pid = action.patient_id
        if pid is None:
            reward -= 2.0
            return reward, priority_ok

        target = next((p for p in patients_after_dynamics if p.id == pid), None)
        if target is None:
            reward -= 2.0
            return reward, priority_ok

        if rt == "icu_bed":
            if target.needs_ICU:
                reward += 2.0
            else:
                reward -= 2.0
        elif rt in ("physician", "doctor"):
            if target.severity_score >= _MODERATE_LO:
                reward += 2.0
            else:
                reward -= 1.25
        elif rt == "equipment":
            if target.severity_score >= _CRITICAL_LO or target.needs_ICU:
                reward += 2.0
            else:
                reward -= 1.25
        else:
            reward -= 2.0

        return reward, priority_ok

    return reward, priority_ok
