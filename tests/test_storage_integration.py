"""Opt-in real database tests using a unique schema/key, never existing records."""

import asyncio
import os
import unittest
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import asyncpg
from redis.asyncio import Redis

from voice_agent.shared.errors import OutcomeConflict
from voice_agent.shared.models import CallOutcome, CallRequest, CallSession, CallStatus, utc_now
from voice_agent.storage.postgres import PostgresOutcomeRepository
from voice_agent.storage.redis import RedisSessionStore


@unittest.skipUnless(
    os.getenv("TEST_POSTGRES_DSN"), "Set TEST_POSTGRES_DSN for real PostgreSQL tests"
)
class PostgresTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_admission_and_immutable_terminal_outcome(self) -> None:
        schema = "voice_test_" + uuid4().hex
        connection = await asyncpg.connect(os.environ["TEST_POSTGRES_DSN"])
        try:
            await connection.execute('CREATE SCHEMA "' + schema + '"')
            await connection.execute('SET search_path TO "' + schema + '"')
            await connection.execute(Path("migrations/001_voice_calls.sql").read_text())
            async with asyncpg.create_pool(
                os.environ["TEST_POSTGRES_DSN"],
                min_size=1,
                max_size=3,
                server_settings={"search_path": schema},
            ) as pool:
                repository = PostgresOutcomeRepository(pool)
                session = CallSession(CallRequest("attempt", "account", "prompt"))
                admitted = await asyncio.gather(*(repository.begin(session) for _ in range(10)))
                self.assertEqual(sum(admitted), 1)
                outcome = CallOutcome(
                    "attempt",
                    "account",
                    CallStatus.COMPLETED,
                    "done",
                    "",
                    session.started_at,
                    utc_now(),
                    (),
                )
                await repository.finish(outcome)
                await repository.finish(outcome)
                with self.assertRaises(OutcomeConflict):
                    await repository.finish(replace(outcome, disposition="different"))
        finally:
            await connection.execute('DROP SCHEMA IF EXISTS "' + schema + '" CASCADE')
            await connection.close()


@unittest.skipUnless(os.getenv("TEST_REDIS_URL"), "Set TEST_REDIS_URL for real Redis tests")
class RedisTests(unittest.IsolatedAsyncioTestCase):
    async def test_ttl_and_snapshot_cleanup(self) -> None:
        async with Redis.from_url(os.environ["TEST_REDIS_URL"], decode_responses=True) as client:
            prefix = "voice:test:" + uuid4().hex + ":"
            store = RedisSessionStore(client, prefix)
            try:
                await store.put("attempt", "payload", 30)
                self.assertEqual(await store.get("attempt"), "payload")
                self.assertGreater(await client.ttl(prefix + "attempt"), 0)
                await store.delete("attempt")
                self.assertIsNone(await store.get("attempt"))
            finally:
                await store.delete("attempt")
