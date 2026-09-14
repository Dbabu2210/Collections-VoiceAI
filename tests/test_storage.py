"""Storage contracts, recovery serialization, and cache outage behavior."""

import asyncio
import unittest
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal

from voice_agent.calls.human_manager import HumanCallManager
from voice_agent.config import Settings
from voice_agent.personas.models import PaymentPromise
from voice_agent.shared.errors import OutcomeConflict
from voice_agent.shared.models import (
    CallOutcome,
    CallRequest,
    CallSession,
    CallStatus,
    SessionResult,
    utc_now,
)
from voice_agent.shared.ports import CallTransport
from voice_agent.storage.memory import MemoryOutcomeRepository, MemorySessionStore
from voice_agent.storage.serialization import decode_outcome, encode_outcome
from voice_agent.transports.scripted import ScriptedTransport


class ImmediateGateway:
    async def handle(self, session: CallSession, transport: CallTransport) -> SessionResult:
        return SessionResult()


class SlowTerminalStore(MemorySessionStore):
    async def put(self, call_id: str, payload: str, ttl_seconds: int) -> None:
        if '"state": "active"' not in payload:
            await asyncio.Event().wait()
        await super().put(call_id, payload, ttl_seconds)


class StorageTests(unittest.IsolatedAsyncioTestCase):
    async def test_confirmed_promise_round_trips_in_terminal_outcome(self) -> None:
        started = utc_now()
        promise = PaymentPromise(Decimal("1250.50"), started.date() + timedelta(days=2), started)
        outcome = CallOutcome(
            "attempt",
            "account",
            CallStatus.COMPLETED,
            "promise_to_pay_confirmed",
            "",
            started,
            started,
            (),
            final_language="ta-IN",
            promise_to_pay=promise,
        )
        restored = decode_outcome(encode_outcome(outcome))
        self.assertEqual(restored.promise_to_pay, promise)
        self.assertEqual(restored.final_language, "ta-IN")

    async def test_terminal_write_is_idempotent_but_conflicts_are_rejected(self) -> None:
        repository = MemoryOutcomeRepository()
        request = CallRequest("attempt", "account", "prompt")
        session = CallSession(request)
        self.assertTrue(await repository.begin(session))
        self.assertFalse(await repository.begin(session))
        outcome = CallOutcome(
            "attempt",
            "account",
            CallStatus.COMPLETED,
            "done",
            "summary",
            session.started_at,
            utc_now(),
            (),
        )
        await repository.finish(outcome)
        await repository.finish(decode_outcome(encode_outcome(outcome)))
        with self.assertRaises(OutcomeConflict):
            await repository.finish(replace(outcome, disposition="different"))
        with self.assertRaises(OutcomeConflict):
            await repository.finish(replace(outcome, account_id="another"))

    async def test_expired_snapshot_is_unavailable(self) -> None:
        store = MemorySessionStore()
        await store.put("attempt", "payload", -1)
        self.assertIsNone(await store.get("attempt"))

    async def test_slow_redis_staging_does_not_prevent_postgres_commit(self) -> None:
        outcomes = MemoryOutcomeRepository()
        manager = HumanCallManager(
            SlowTerminalStore(),
            outcomes,
            ImmediateGateway(),
            Settings(persistence_timeout_seconds=0.01, usage_log_dir=""),
        )
        outcome = await manager.run(
            CallRequest("attempt", "account", "prompt"), ScriptedTransport([])
        )
        self.assertEqual(outcomes.outcomes["attempt"], outcome)
