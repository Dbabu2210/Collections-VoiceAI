"""Explicit worker resource ownership; importing this module performs no I/O."""

from contextlib import AsyncExitStack
from types import TracebackType
from typing import Optional, Type

import httpx
from sarvamai import AsyncSarvamAI

from voice_agent.calls.agent_manager import AgentManager
from voice_agent.config import Settings
from voice_agent.orchestration.orchestrator import Orchestrator
from voice_agent.personas.assessment import LocalTurnAnalyzer, ModelTurnAnalyzer, TurnAnalyzer
from voice_agent.personas.evidence import EvidenceStore, LocalEvidenceStore
from voice_agent.personas.service import PersonaService
from voice_agent.providers.factory import build_providers
from voice_agent.shared.ports import OutcomeRepository, SessionStore, StreamingSpeechRecognizer
from voice_agent.storage.memory import MemoryOutcomeRepository, MemorySessionStore


class AgentRuntime:
    """Own one worker's provider clients, stores, manager, and orchestrator.

    Construct without I/O, enter once to allocate resources, exit to drain calls
    before closing clients. Demo consent belongs in tools/demo before entry.
    """

    def __init__(
        self, settings: Settings, ephemeral: bool = False, evidence: Optional[EvidenceStore] = None
    ) -> None:
        """Accept validated settings, storage mode, and an explicit evidence source."""
        self._settings = settings
        self._ephemeral = ephemeral
        self._evidence = evidence if evidence is not None else LocalEvidenceStore({})
        self._stack = AsyncExitStack()
        self._manager: Optional[AgentManager] = None
        self._recognizer: Optional[StreamingSpeechRecognizer] = None
        self._entered = False

    @property
    def streaming_recognizer(self) -> Optional[StreamingSpeechRecognizer]:
        """Return the worker's realtime recognizer so a transport can stream into it."""
        return self._recognizer

    async def __aenter__(self) -> AgentManager:
        """Allocate the worker once and return its ready AI call manager."""
        if self._entered:
            raise RuntimeError("AgentRuntime instances are single-use")
        self._entered = True
        try:
            self._manager = await self._open()
            return self._manager
        except BaseException:
            await self._stack.aclose()
            raise

    async def _open(self) -> AgentManager:
        settings = self._settings
        http_client = await self._stack.enter_async_context(
            httpx.AsyncClient(
                follow_redirects=False,
                timeout=httpx.Timeout(settings.request_timeout_seconds),
                limits=httpx.Limits(
                    max_connections=settings.max_provider_requests * 3,
                    max_keepalive_connections=settings.max_provider_requests * 3,
                ),
            )
        )
        # Get your Sarvam AI API subscription key here: https://dashboard.sarvam.ai/admin
        # The SDK uses this owned pool; all vendor requests go through SDK methods.
        client = AsyncSarvamAI(
            api_subscription_key=settings.sarvam_api_key,
            timeout=settings.request_timeout_seconds,
            httpx_client=http_client,
        )
        providers = build_providers(client, settings)
        self._recognizer = providers.streaming_asr
        sessions: SessionStore
        outcomes: OutcomeRepository
        if self._ephemeral:
            sessions = MemorySessionStore()
            outcomes = MemoryOutcomeRepository()
        else:
            import asyncpg
            from redis.asyncio import Redis

            from voice_agent.storage.postgres import PostgresOutcomeRepository
            from voice_agent.storage.redis import RedisSessionStore

            if not settings.postgres_dsn:
                raise ValueError("POSTGRES_DSN is required for durable workers")
            pool = await self._stack.enter_async_context(
                asyncpg.create_pool(
                    settings.postgres_dsn,
                    min_size=1,
                    max_size=10,
                    command_timeout=settings.persistence_timeout_seconds,
                )
            )
            redis = Redis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_timeout=settings.persistence_timeout_seconds,
                socket_connect_timeout=settings.persistence_timeout_seconds,
            )
            await self._stack.enter_async_context(redis)
            await redis.ping()
            await pool.fetchval("SELECT call_id FROM voice_calls LIMIT 1")
            sessions = RedisSessionStore(redis)
            outcomes = PostgresOutcomeRepository(pool)
        analyzer: TurnAnalyzer = (
            ModelTurnAnalyzer(providers.llm)
            if settings.turn_analyzer == "model"
            else LocalTurnAnalyzer()
        )
        personas = PersonaService(
            analyzer,
            self._evidence,
            minimum_promise_dpd=settings.minimum_promise_dpd,
            max_ptp_window=settings.max_ptp_window,
            agent_name=settings.agent_name,
        )
        return AgentManager(
            sessions, outcomes, Orchestrator(providers, settings, personas), settings
        )

    async def __aexit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        """Drain call tasks, then close all worker-owned resources in reverse order."""
        try:
            if self._manager is not None:
                await self._manager.shutdown()
        finally:
            await self._stack.aclose()
