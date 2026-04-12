"""
Typed OpenEnv client for Clinical Triage Sequencer.

OpenEnv 0.2 exposes :class:`openenv.core.env_client.EnvClient` for WebSocket
sessions (documented in tutorials as HTTPEnvClient).
"""

from __future__ import annotations

from typing import Any, Dict

from openenv.core.client_types import StepResult
from openenv.core.env_client import EnvClient as HTTPEnvClient

from models import TriageAction, TriageObservation, TriageState


class ClinicalTriageSequencerClient(HTTPEnvClient[TriageAction, TriageObservation, TriageState]):
    """Remote clinical triage environment with typed actions, observations, and state."""

    def _step_payload(self, action: TriageAction) -> Dict[str, Any]:
        return action.model_dump()

    def _parse_result(self, payload: Dict[str, Any]) -> StepResult[TriageObservation]:
        raw_obs = payload.get("observation", {})
        observation = TriageObservation.model_validate(raw_obs)
        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict[str, Any]) -> TriageState:
        return TriageState.model_validate(payload)
