"""PostgreSQL admission and immutable terminal records using a shared pool."""

from typing import Optional

import asyncpg

from voice_agent.shared.errors import OutcomeConflict
from voice_agent.shared.models import CallOutcome, CallSession
from voice_agent.storage.serialization import decode_outcome, encode_outcome


class PostgresOutcomeRepository:
    """Persist call attempts; unique IDs prevent duplicate work across workers."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        """Accept a worker-owned pool; schema migration is a deployment step."""
        self._pool = pool

    async def begin(self, session: CallSession) -> bool:
        """Atomically admit a call ID; return False for active or completed duplicates."""
        result = await self._pool.fetchval(
            "INSERT INTO voice_calls (call_id, account_id, started_at) VALUES ($1, $2, $3) "
            "ON CONFLICT (call_id) DO NOTHING RETURNING call_id",
            session.request.call_id,
            session.request.account_id,
            session.started_at,
        )
        return result is not None

    async def finish(self, outcome: CallOutcome) -> None:
        """Commit an immutable result; allow retries only for an identical payload."""
        payload = encode_outcome(outcome)
        result = await self._pool.fetchval(
            "UPDATE voice_calls SET ended_at = $3, outcome = $4::jsonb "
            "WHERE call_id = $1 AND account_id = $2 "
            "AND (outcome IS NULL OR outcome = $4::jsonb) RETURNING call_id",
            outcome.call_id,
            outcome.account_id,
            outcome.ended_at,
            payload,
        )
        if result is None:
            raise OutcomeConflict("Missing admission or conflicting terminal outcome")

    async def get(self, call_id: str) -> Optional[CallOutcome]:
        """Return a committed outcome without redialing or restarting the attempt."""
        payload = await self._pool.fetchval(
            "SELECT outcome::text FROM voice_calls WHERE call_id = $1", call_id
        )
        return decode_outcome(payload) if payload is not None else None
