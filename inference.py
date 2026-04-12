"""
Baseline inference roll-out for Clinical Triage OpenEnv (OpenEnv submission layout).

Runs a greedy severity-first treat policy against a live server via the
typed client.  When HF_TOKEN is available the agent can optionally defer
to an LLM hosted on the HuggingFace router.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

from openai import OpenAI

from client import ClinicalTriageSequencerClient
from models import TriageAction

ENV_NAME = "clinical_triage_env"
DEFAULT_API_BASE_URL = "https://router.huggingface.co/v1"
DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-72B-Instruct"
LLM_MAX_TOKENS = 90
LLM_TEMPERATURE = 0.0

# Per-task step budgets – mirror server/tasks.py so the agent
# runs through the full episode and receives the composite grade.
_TASK_MAX_STEPS = {"easy": 15, "medium": 15, "hard": 15}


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


def _env_text(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------

def _make_llm_client() -> tuple[Optional[OpenAI], str, bool]:
    """
    Uses HF router + HF token with OpenAI client (no paid OpenAI key required).
    Falls back to heuristic mode when token/model are missing.
    """
    api_base = _env_text("API_BASE_URL", DEFAULT_API_BASE_URL)
    model_name = _env_text("MODEL_NAME", DEFAULT_MODEL_NAME)
    hf_token = None
    openai_key = _env_text("OPENAI_API_KEY")
    api_key = hf_token or openai_key
    if not model_name or not api_key:
        return None, model_name or "baseline", False
    return OpenAI(base_url=api_base, api_key=api_key), model_name, True


def _obs_snapshot(observation) -> str:
    top = sorted(
        observation.patient_list,
        key=lambda p: (p.severity_score + p.deterioration_rate, p.waiting_time),
        reverse=True,
    )[:8]
    rows = []
    for p in top:
        rows.append(
            f"id={p.id}, sev={p.severity_score:.3f}, wait={p.waiting_time}, "
            f"det={p.deterioration_rate:.3f}, icu={str(bool(getattr(p, 'needs_ICU', False))).lower()}, "
            f"unc={float(getattr(p, 'uncertainty_level', 0.0)):.3f}"
        )
    patient_text = "\n".join(rows) if rows else "none"
    return (
        f"task={getattr(observation, 'task', 'easy')}\n"
        f"time={observation.current_time}\n"
        f"emergency={str(observation.emergency_flag).lower()}\n"
        f"doctors={observation.available_doctors}, icu_beds={observation.available_ICU_beds}, "
        f"equipment={observation.available_equipment}\n"
        f"incoming_rate={observation.incoming_patient_rate:.3f}\n"
        f"patients:\n{patient_text}\n"
    )


def _safe_action_from_dict(data: dict, observation) -> Optional[TriageAction]:
    if not isinstance(data, dict):
        return None
    at = str(data.get("action_type", "")).strip().lower()
    pid_raw = data.get("patient_id")
    rt = data.get("resource_type")

    valid_ids = {p.id for p in observation.patient_list}
    pid: Optional[int] = None
    if isinstance(pid_raw, int):
        pid = pid_raw
    elif isinstance(pid_raw, str) and pid_raw.isdigit():
        pid = int(pid_raw)
    if pid is not None and pid not in valid_ids:
        pid = None

    if at == "wait":
        return TriageAction(action_type="wait", patient_id=None, resource_type=None)
    if at == "treat":
        if pid is None:
            return None
        return TriageAction(action_type="treat", patient_id=pid, resource_type=None)
    if at == "assign_resource":
        if pid is None:
            return None
        resource = str(rt or "").strip().lower()
        if resource not in ("icu_bed", "doctor", "physician", "equipment"):
            return None
        return TriageAction(action_type="assign_resource", patient_id=pid, resource_type=resource)
    return None


def _llm_action(client: OpenAI, model_name: str, observation) -> Optional[TriageAction]:
    msg = (
        "You are a triage controller. Output ONLY compact JSON with keys: "
        "action_type, patient_id, resource_type.\n"
        "Allowed action_type: treat | assign_resource | wait.\n"
        "Rules: choose one existing patient id; if no safe action, use wait.\n\n"
        f"{_obs_snapshot(observation)}"
    )
    resp = client.chat.completions.create(
        model=model_name,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
        messages=[
            {"role": "system", "content": "Return only JSON. No markdown."},
            {"role": "user", "content": msg},
        ],
    )
    content = (resp.choices[0].message.content or "").strip()
    if not content:
        return None

    # Best-effort JSON extraction.
    if content.startswith("```"):
        content = content.strip("`").replace("json", "", 1).strip()
    start = content.find("{")
    end = content.rfind("}")
    if start >= 0 and end > start:
        content = content[start : end + 1]
    try:
        payload = json.loads(content)
    except Exception:
        return None
    return _safe_action_from_dict(payload, observation)


# ---------------------------------------------------------------------------
# Heuristic baseline
# ---------------------------------------------------------------------------

def _baseline_action(observation) -> TriageAction:
    """Greedy severity-first heuristic with task-aware adjustments."""

    if not observation.patient_list:
        return TriageAction(action_type="wait", patient_id=None, resource_type=None)

    if getattr(observation, "available_doctors", 1) == 0:
        # No doctors available — try assigning ICU bed to the sickest ICU-needer
        icu_patients = [
            p for p in observation.patient_list
            if getattr(p, "needs_ICU", False)
        ]
        if icu_patients and getattr(observation, "available_ICU_beds", 0) > 0:
            chosen = max(icu_patients, key=lambda p: p.severity_score)
            return TriageAction(
                action_type="assign_resource",
                patient_id=chosen.id,
                resource_type="icu_bed",
            )
        return TriageAction(action_type="wait", patient_id=None, resource_type=None)

    patients = list(observation.patient_list)
    task = getattr(observation, "task", "easy")
    emergency = getattr(observation, "emergency_flag", False)

    # --------------------------------------------------
    # ULTRA-CRITICAL (immediate danger: sev + det > 0.85)
    # --------------------------------------------------
    ultra_critical = [
        p for p in patients
        if p.severity_score + p.deterioration_rate > 0.85
    ]
    if ultra_critical:
        chosen = max(
            ultra_critical,
            key=lambda p: p.severity_score + p.deterioration_rate + 0.15 * p.waiting_time,
        )
        return TriageAction(action_type="treat", patient_id=chosen.id)

    # --------------------------------------------------
    # CRITICAL (severity >= 0.65)
    # --------------------------------------------------
    critical_patients = [p for p in patients if p.severity_score >= 0.65]
    if critical_patients:
        chosen = max(
            critical_patients,
            key=lambda p: p.severity_score + 0.2 * p.waiting_time + 0.5 * p.deterioration_rate,
        )
        return TriageAction(action_type="treat", patient_id=chosen.id)

    # --------------------------------------------------
    # PRIORITY FUNCTION for remaining patients
    # --------------------------------------------------
    def priority_score(patient):
        severity = patient.severity_score
        waiting = patient.waiting_time
        deterioration = patient.deterioration_rate
        icu_bonus = 2.0 if getattr(patient, "needs_ICU", False) else 0.0
        uncertainty = getattr(patient, "uncertainty_level", 0.0)

        priority = (
            3.0 * severity
            + 0.8 * waiting
            + 4.0 * deterioration
            + icu_bonus
        )

        # Future risk
        future_risk = severity + 2.5 * deterioration
        priority += future_risk

        # Death risk boost
        if severity + deterioration > 0.8:
            priority += 8.0

        # Task-aware adjustments
        if task == "easy":
            if severity < 0.3 and waiting < 2:
                priority -= 3.0
        elif task == "medium":
            priority += 0.8 * uncertainty
        elif task == "hard":
            priority += 4.0 * (severity + deterioration)

        # Emergency boost
        if emergency:
            priority += 3.0 * severity

        return priority

    chosen = max(patients, key=priority_score)
    return TriageAction(action_type="treat", patient_id=chosen.id, resource_type=None)

def run_episode(
    *,
    task_name: str,
    openenv_base_url: str,
    reset_seed: int,
) -> tuple[bool, int, float, List[float]]:

    llm_client, model_name, llm_enabled = _make_llm_client()

    max_steps = _TASK_MAX_STEPS.get(task_name, 80)

    print(
        f"[START] task={task_name} env={ENV_NAME} model={model_name} "
        f"llm={str(llm_enabled).lower()} max_steps={max_steps}",
        flush=True,
    )

    rewards_hist: List[float] = []
    total_reward = 0.0
    steps_taken = 0

    client = ClinicalTriageSequencerClient(base_url=openenv_base_url)

    try:
        # ✅ FIX: use sync wrapper
        with client.sync() as env:

            # -------- RESET -------- #
            reset_result = env.reset(seed=reset_seed, task=task_name)
            obs = reset_result.observation
            done = bool(reset_result.done)

            if reset_result.reward is not None:
                total_reward += float(reset_result.reward)

            # -------- MAIN LOOP -------- #
            while not done and steps_taken < max_steps:

                action = None

                if llm_enabled and llm_client is not None:
                    try:
                        action = _llm_action(llm_client, model_name, obs)
                    except Exception:
                        action = None

                if action is None:
                    action = _baseline_action(obs)

                step_result = env.step(action)
                steps_taken += 1

                r_val = float(step_result.reward or 0.0)
                total_reward += r_val
                rewards_hist.append(r_val)

                done = bool(step_result.done)
                obs = step_result.observation

                print(
                    f"[STEP] step={steps_taken} action={_action_str(action)} "
                    f"reward={r_val:.2f} done={str(done).lower()} error=null",
                    flush=True,
                )

            # -------- SCORE -------- #
            try:
                state = env.state()
                grade = getattr(state, "episode_grade", None)

                if grade is not None:
                    score = max(0.0, min(1.0, float(grade)))
                else:
                    max_possible = max_steps * 10.0
                    score = max(0.0, min(1.0, total_reward / max_possible))

            except Exception:
                max_possible = max_steps * 10.0
                score = max(0.0, min(1.0, total_reward / max_possible))

        return True, steps_taken, score, rewards_hist

    except Exception as e:
        print(f"[ERROR] task={task_name} exception={e}", flush=True)
        return False, steps_taken, 0.0, rewards_hist

# ---------------------------------------------------------------------------
# Multi-task runner
# ---------------------------------------------------------------------------

def _run_tasks(tasks: List[str], openenv_url: str, seed: int) -> int:
    rows = []
    any_fail = False
    for i, task in enumerate(tasks):
        success = False
        steps = 0
        score = 0.0
        rewards: List[float] = []
        try:
            success, steps, score, rewards = run_episode(
                task_name=task,
                openenv_base_url=openenv_url,
                reset_seed=int(seed + i),
            )
        except Exception as exc:
            print(f"[ERROR] task={task} exception={exc}", flush=True)
            success = False
        finally:
            print(
                f"[END] task={task} success={str(success).lower()} steps={steps} "
                f"score={score:.4f} rewards={_fmt_reward_list(rewards)}",
                flush=True,
            )
        rows.append((task, success, steps, score))
        if not success:
            any_fail = True

    if rows:
        mean_score = sum(r[3] for r in rows) / len(rows)
        print("[SUMMARY] baseline_scores", flush=True)
        for task, success, steps, score in rows:
            print(
                f"  - task={task} success={str(success).lower()} steps={steps} score={score:.4f}",
                flush=True,
            )
        print(f"  - mean_score={mean_score:.4f}", flush=True)

    return 1 if any_fail else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Clinical Triage baseline inference")
    parser.add_argument(
        "--task",
        default=os.environ.get("TASK", "all"),
        help="Task: easy | medium | hard | all",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--openenv-url",
        default=os.environ.get("OPENENV_BASE_URL", "http://127.0.0.1:7860/api"),
        help="OpenEnv server base URL",
    )
    args = parser.parse_args()

    task = str(args.task).lower().strip()
    if task == "all":
        tasks = ["easy", "medium", "hard"]
    elif task in ("easy", "medium", "hard"):
        tasks = [task]
    else:
        tasks = ["easy", "medium", "hard"]

    exit_code = _run_tasks(tasks, args.openenv_url, int(args.seed))
    if exit_code != 0:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
