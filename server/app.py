"""
FastAPI entrypoint for the Clinical Triage Sequencer OpenEnv.

Uses create_fastapi_app with the environment class as a factory (callable),
per OpenEnv requirements for session lifecycle.
"""

from openenv.core.env_server.http_server import create_fastapi_app

from models import TriageAction, TriageObservation

from .environment import ClinicalTriageEnvironment

app = create_fastapi_app(
    ClinicalTriageEnvironment,
    TriageAction,
    TriageObservation,
)
