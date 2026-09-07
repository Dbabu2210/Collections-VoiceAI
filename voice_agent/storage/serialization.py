"""Versioned JSON payloads shared by Redis and PostgreSQL."""

import json

from pydantic import TypeAdapter

from voice_agent.shared.models import CallOutcome, CallSession

_OUTCOME = TypeAdapter(CallOutcome)


def encode_outcome(outcome: CallOutcome) -> str:
    """Accept a terminal record; return JSON suitable for storage and recovery."""
    return _OUTCOME.dump_json(outcome).decode("utf-8")


def decode_outcome(payload: str) -> CallOutcome:
    """Validate stored JSON and reconstruct the immutable terminal record."""
    return _OUTCOME.validate_json(payload)


def encode_session(session: CallSession) -> str:
    """Return a minimal active snapshot without storing the trusted system prompt."""
    return json.dumps(
        {
            "schema_version": 1,
            "call_id": session.request.call_id,
            "account_id": session.request.account_id,
            "started_at": session.started_at.isoformat(),
            "state": "active",
        }
    )
