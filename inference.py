"""
Baseline inference roll-out for Clinical Triage OpenEnv (OpenEnv submission layout).

Runs a greedy severity-first treat policy against a live server via WebSocket client.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List

from openai import OpenAI

from client import ClinicalTriageSequencerClient
from models import TriageAction

ENV_NAME = "clinical_triage_env"
MAX_STEPS = 20
MAX_POSSIBLE_REWARD_PER_STEP = 10.0


def _fmt_reward_list(values: List[float]) -> str:
    return ",".join(f"{v:.2f}" for v in values)


def _action_str(action: TriageAction) -> str:
    if action.action_type == "treat" and action.patient_id is not None:
        return f"treat patient_id={action.patient_id}"
    if action.action_type == "assign_resource":
        r = action.resource_type or "none"
        p = action.patient_id if action.patient_id is not None else "none"
        return f"assign_resource patient_id={p} resource={r}"
    return "wait"


def _baseline_action(observation) -> TriageAction:
    # --- Edge cases ---
    if not observation.patient_list:
        return TriageAction(action_type="wait", patient_id=None, resource_type=None)

    if getattr(observation, "available_doctors", 1) == 0:
        return TriageAction(action_type="wait", patient_id=None, resource_type=None)

    patients = observation.patient_list
    task = getattr(observation, "task", "easy")
    emergency = getattr(observation, "emergency_flag", False)

    # --------------------------------------------------
    # EASY TASK IMPROVEMENT (filter low-priority patients)
    # --------------------------------------------------
    if task == "easy":
        filtered = [
            p for p in patients
            if p.severity_score > 0.4 or p.waiting_time > 2
        ]
        if filtered:
            patients = filtered

    # --------------------------------------------------
    # ULTRA-CRITICAL (immediate danger)
    # --------------------------------------------------
    ultra_critical = [
        p for p in patients
        if p.severity_score + p.deterioration_rate > 0.95
    ]
    if ultra_critical:
        chosen = max(
            ultra_critical,
            key=lambda p: p.severity_score + p.deterioration_rate
        )
        return TriageAction(action_type="treat", patient_id=chosen.id)

    # --------------------------------------------------
    # CRITICAL
    # --------------------------------------------------
    critical_patients = [
        p for p in patients
        if p.severity_score >= 0.7
    ]
    if critical_patients:
        chosen = max(critical_patients, key=lambda p: p.severity_score)
        return TriageAction(action_type="treat", patient_id=chosen.id)

    # --------------------------------------------------
    # FUTURE CRITICAL
    # --------------------------------------------------
    future_critical = [
        p for p in patients
        if p.severity_score + p.deterioration_rate >= 0.85
    ]
    if future_critical:
        chosen = max(
            future_critical,
            key=lambda p: p.severity_score + p.deterioration_rate
        )
        return TriageAction(action_type="treat", patient_id=chosen.id)

    # --------------------------------------------------
    # PRIORITY FUNCTION
    # --------------------------------------------------
    def priority_score(patient):
        severity = patient.severity_score
        waiting = patient.waiting_time
        deterioration = patient.deterioration_rate
        icu_bonus = 3.0 if getattr(patient, "needs_ICU", False) else 0.0
        uncertainty = getattr(patient, "uncertainty_level", 0.0)

        priority = (
            2.0 * severity
            + 0.7 * waiting
            + 3.0 * deterioration
            + icu_bonus
        )

        # Future risk
        future_risk = severity + 2.0 * deterioration
        priority += future_risk

        # Death risk boost
        if severity + deterioration > 0.9:
            priority += 10.0

        # Low priority penalty
        if severity < 0.3 and waiting < 2:
            priority -= 5.0

        # Easy-specific refinement
        if task == "easy" and severity < 0.4:
            priority -= 3.0

        # Task-aware adjustments
        if task == "medium":
            priority += 0.5 * uncertainty
        elif task == "hard":
            priority += 3.0 * (severity + deterioration)

        # Emergency boost
        if emergency:
            priority += 2.0 * severity

        return priority

    chosen = max(patients, key=priority_score)

    return TriageAction(
        action_type="treat",
        patient_id=chosen.id,
        resource_type=None
    )

def run_episode(
    *,
    task_name: str,
    openenv_base_url: str,
    reset_seed: int,
) -> tuple[bool, int, float, List[float]]:
    """
    Returns (success, steps_taken, score_0_1, reward_history).

    success is True only if the full loop completed without raising.
    """
    api_base = os.environ.get("API_BASE_URL", "").strip()
    model_name = os.environ.get("MODEL_NAME", "baseline").strip()
    hf_token = os.environ.get("HF_TOKEN", "").strip()

    print(
        f"[START] task={task_name} env={ENV_NAME} model={model_name}",
        flush=True,
    )

    _ = OpenAI(
        base_url=api_base ,
        api_key=hf_token or os.environ.get("OPENAI_API_KEY", "") or "not-needed",
    )

    max_possible = MAX_STEPS * MAX_POSSIBLE_REWARD_PER_STEP
    rewards_hist: List[float] = []
    total_reward = 0.0
    steps_taken = 0

    client = ClinicalTriageSequencerClient(base_url=openenv_base_url)
    with client.sync() as env:
        reset_result = env.reset(seed=reset_seed, task=task_name)
        obs = reset_result.observation
        done = bool(reset_result.done)
        if reset_result.reward is not None:
            total_reward += float(reset_result.reward)

        while not done and steps_taken < MAX_STEPS:
            action = _baseline_action(obs)
            step_result = env.step(action)
            steps_taken += 1

            r = step_result.reward
            r_val = float(r) if r is not None else 0.0
            total_reward += r_val
            rewards_hist.append(r_val)

            done = bool(step_result.done)
            obs = step_result.observation

            print(
                f"[STEP] step={steps_taken} action={_action_str(action)} "
                f"reward={r_val:.2f} done={str(done).lower()} error=null",
                flush=True,
            )

        raw = total_reward / max_possible if max_possible > 0 else 0.0
        score = max(0.0, min(1.0, raw))

    return True, steps_taken, score, rewards_hist


def main() -> None:
    parser = argparse.ArgumentParser(description="Clinical Triage baseline inference")
    parser.add_argument(
        "--task",
        default=os.environ.get("TASK", "easy"),
        help="Task: easy | medium | hard",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--openenv-url",
        default=os.environ.get("OPENENV_BASE_URL", "http://127.0.0.1:8000"),
        help="OpenEnv server base URL",
    )
    args = parser.parse_args()

    task = str(args.task).lower().strip()
    if task not in ("easy", "medium", "hard"):
        task = "easy"

    success = False
    steps = 0
    score = 0.0
    rewards: List[float] = []

    try:
        success, steps, score, rewards = run_episode(
            task_name=task,
            openenv_base_url=args.openenv_url,
            reset_seed=int(args.seed),
        )
    except Exception:
        success = False
    finally:
        print(
            f"[END] success={str(success).lower()} steps={steps} "
            f"score={score:.4f} rewards={_fmt_reward_list(rewards)}",
            flush=True,
        )

    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()