"""
Typed domain and wire models for the Clinical Triage Sequencer OpenEnv.

Patient and observation/state types are Pydantic models for JSON validation and
serialization with OpenEnv.
"""

from __future__ import annotations

from typing import List, Literal, Optional

from openenv.core.env_server.types import Action, Observation, State
from pydantic import BaseModel, Field

ACTION_TYPES = Literal["treat", "assign_resource", "wait"]


class Patient(BaseModel):
    """Single patient in the triage queue with latent severity and uncertainty."""

    id: int
    severity_score: float
    waiting_time: int
    condition: str
    age: int
    deterioration_rate: float
    needs_ICU: bool
    uncertainty_level: float
    arrival_time: int


class TriageAction(Action):
    """Discrete triage decision: treat, reserve a resource, or defer (wait)."""

    action_type: ACTION_TYPES = Field(
        ...,
        description="High-level triage verb: treat, assign_resource, or wait",
    )
    patient_id: Optional[int] = Field(
        default=None,
        description="Target patient when action applies to an individual",
    )
    resource_type: Optional[str] = Field(
        default=None,
        description="Resource key when action_type is assign_resource (e.g. icu_bed, physician)",
    )


class TriageObservation(Observation):
    """What the agent sees: queue snapshot plus hospital capacity and load signals."""

    patient_list: List[Patient] = Field(default_factory=list)
    available_doctors: int = Field(default=0, ge=0)
    available_ICU_beds: int = Field(default=0, ge=0)
    available_equipment: int = Field(default=0, ge=0)
    current_time: int = Field(default=0, ge=0)
    emergency_flag: bool = False
    incoming_patient_rate: float = 0.0

    task: str = Field(default="easy", description="Active curriculum task id")

    # Required by OpenEnv (explicit on schema for graders / tooling)
    done: bool = False
    reward: Optional[float] = None


class TriageState(State):
    """Episode-level counters; distinct from per-step clinical observations."""

    step_count: int = Field(default=0, ge=0)
    total_reward: float = Field(default=0.0)
    patients_processed: int = Field(default=0, ge=0)
    patients_lost: int = Field(default=0, ge=0)

    total_patients: int = Field(default=0, ge=0, description="All patients admitted this episode")
    treated_patients: int = Field(default=0, ge=0)
    deaths: int = Field(default=0, ge=0)
    avg_waiting_time: float = Field(
        default=0.0,
        ge=0.0,
        description="Running mean queue wait (mean of per-step queue averages)",
    )

    triage_accuracy: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Fraction of evaluated treat actions that matched policy priority",
    )
    episode_grade: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Composite score when episode terminates",
    )
