"""Call lifecycle template shared by automated and human call managers."""

import asyncio
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Set

from voice_agent.config import Settings
from voice_agent.shared.errors import CapacityExceeded, DuplicateCall
from voice_agent.shared.models import (
    CallOutcome,
    CallRequest,
    CallSession,
    CallStatus,
    SessionResult,
    utc_now,
)
from voice_agent.shared.ports import CallTransport, OutcomeRepository, SessionStore
from voice_agent.shared.usage import CallUsage, UsageWriter, track_call
from voice_agent.storage.serialization import encode_outcome, encode_session

_LOG = logging.getLogger(__name__)


class CallManager(ABC):
    """Own admission, lifecycle hooks, cancellation, and terminal persistence.

    Subclasses implement execute; on_started/on_finished are deliberate subclass
    hooks, not injected callbacks. Use one manager per handling mode per worker.
    The caller awaits run and owns that task; shutdown cancels and drains all
    admitted tasks before shared network/database clients are closed.
    """

    def __init__(
        self, sessions: SessionStore, outcomes: OutcomeRepository, settings: Settings
    ) -> None:
        """Accept temporary/durable stores and limits; perform no I/O."""
        self._sessions = sessions
        self._outcomes = outcomes
        self._settings = settings
        self._tasks: Set[asyncio.Task[object]] = set()
        self._closing = False
        # Usage accounting is local file output, never a dependency of a call: an
        # empty directory setting turns it off and changes nothing else.
        self._usage = (
            UsageWriter(Path(settings.usage_log_dir)) if settings.usage_log_dir.strip() else None
        )

    @property
    def active_calls(self) -> int:
        """Return this manager's currently admitted call count."""
        return len(self._tasks)

    async def on_started(self, session: CallSession) -> None:
        """Accept an admitted session; publish a temporary active snapshot."""
        await self._sessions.put(
            session.request.call_id, encode_session(session), self._settings.session_ttl_seconds
        )

    async def on_finished(self, outcome: CallOutcome) -> None:
        """Stage the result, commit it durably, then remove the temporary snapshot.

        Redis failure cannot suppress a PostgreSQL commit. PostgreSQL failure is
        propagated and leaves the staged result available for explicit recovery.
        Never acknowledge the upstream job until run returns successfully.
        """
        try:
            async with asyncio.timeout(self._settings.persistence_timeout_seconds):
                await self._sessions.put(
                    outcome.call_id, encode_outcome(outcome), self._settings.session_ttl_seconds
                )
        except Exception:
            _LOG.error("Unable to stage terminal snapshot", extra={"call_id": outcome.call_id})
        async with asyncio.timeout(self._settings.persistence_timeout_seconds):
            await self._outcomes.finish(outcome)
        try:
            async with asyncio.timeout(self._settings.persistence_timeout_seconds):
                await self._sessions.delete(outcome.call_id)
        except Exception:
            _LOG.warning(
                "Committed outcome; snapshot cleanup failed", extra={"call_id": outcome.call_id}
            )

    @abstractmethod
    async def execute(self, session: CallSession, transport: CallTransport) -> SessionResult:
        """Accept one admitted call; return a result without persisting it."""
        ...

    async def run(self, request: CallRequest, transport: CallTransport) -> CallOutcome:
        """Run one unique call attempt and return its durably committed outcome.

        Args:
            request: Trusted call metadata and a globally unique attempt ID.
            transport: Dedicated transport; ownership transfers on admission.

        Raises:
            CapacityExceeded: No slot available; transport remains caller-owned.
            DuplicateCall: ID already admitted; transport remains caller-owned.
            CancelledError: Cancellation is persisted before it is re-raised.
            Exception: Persistence failure; upstream must not acknowledge the job.
        """
        if self._closing or len(self._tasks) >= self._settings.max_calls:
            raise CapacityExceeded("Call manager is draining or at capacity")
        task = asyncio.current_task()
        if task is None or task in self._tasks:
            raise RuntimeError("Each call requires its own asyncio task")
        # No await between capacity check and reservation on this event loop.
        self._tasks.add(task)
        session = CallSession(request)
        try:
            # Set before anything the call spawns, so every provider request this
            # attempt makes records against this attempt and no other.
            with track_call(request.call_id, request.account_id, request.case_id) as usage:
                return await self._run(request, transport, session, usage)
        finally:
            self._tasks.discard(task)

    async def _run(
        self,
        request: CallRequest,
        transport: CallTransport,
        session: CallSession,
        usage: CallUsage,
    ) -> CallOutcome:
        """Run the admitted attempt itself; the caller owns capacity and accounting."""
        cancelled = False
        admission = asyncio.create_task(self._begin(session))
        while not admission.done():
            try:
                await asyncio.shield(admission)
            except asyncio.CancelledError:
                cancelled = True
        admitted = admission.result()
        if not admitted:
            if cancelled:
                raise asyncio.CancelledError
            raise DuplicateCall("Call attempt is already recorded")
        _LOG.info("Call admitted", extra={"call_id": request.call_id})
        error_code: Optional[str] = None
        try:
            if cancelled:
                raise asyncio.CancelledError
            async with asyncio.timeout(self._settings.call_timeout_seconds):
                await self.on_started(session)
                result = await self.execute(session, transport)
        except asyncio.CancelledError:
            cancelled = True
            error_code = "cancelled"
            result = SessionResult(CallStatus.CANCELLED, "call_cancelled")
        except Exception as exc:
            error_code = type(exc).__name__
            result = SessionResult(CallStatus.FAILED, "call_failed")
            # Without the traceback a failure only reports its exception type,
            # which is not enough to locate it. Stacks carry no customer content.
            _LOG.warning(
                "Call execution failed",
                exc_info=exc,
                extra={"call_id": request.call_id, "error_code": error_code},
            )
        outcome = CallOutcome(
            request.call_id,
            request.account_id,
            result.status,
            result.disposition,
            result.summary,
            session.started_at,
            utc_now(),
            tuple(session.messages),
            error_code,
            final_language=session.language,
            language_history=tuple(session.language_history),
            persona_decisions=tuple(session.conversation.audit),
            interrupted_turns=session.interrupted_turns,
            promise_to_pay=session.conversation.confirmed_promise,
            case_id=request.case_id,
            tool_calls=tuple(session.conversation.tool_audit),
            callback_at=session.conversation.callback_booked,
            claims=tuple(session.conversation.claims),
        )
        usage.interrupted_turns = session.interrupted_turns
        usage.finish(outcome.status.value, outcome.disposition, error_code or "")
        # A separate owned task allows persistence to finish even when a
        # disconnect/shutdown cancels the outer task during finalization.
        finalizer = asyncio.create_task(self._finalize(outcome, transport, usage))
        while not finalizer.done():
            try:
                await asyncio.shield(finalizer)
            except asyncio.CancelledError:
                cancelled = True
        finalizer.result()
        if cancelled:
            raise asyncio.CancelledError
        _LOG.info(
            "Call outcome committed",
            extra={"call_id": outcome.call_id, "status": outcome.status.value},
        )
        return outcome

    async def _begin(self, session: CallSession) -> bool:
        async with asyncio.timeout(self._settings.persistence_timeout_seconds):
            return await self._outcomes.begin(session)

    async def _finalize(
        self, outcome: CallOutcome, transport: CallTransport, usage: CallUsage
    ) -> None:
        try:
            async with asyncio.timeout(self._settings.persistence_timeout_seconds * 3 + 1):
                await self.on_finished(outcome)
        finally:
            try:
                async with asyncio.timeout(self._settings.persistence_timeout_seconds):
                    await transport.close()
            except Exception:
                _LOG.warning("Transport close failed", extra={"call_id": outcome.call_id})
            finally:
                # Written last and off the loop: a usage row is a report, and it
                # must never delay a transport close or fail a committed outcome.
                if self._usage is not None:
                    usage.finish(
                        outcome.status.value, outcome.disposition, outcome.error_code or ""
                    )
                    await asyncio.shield(asyncio.to_thread(self._usage.write, usage))
                    _LOG.info(
                        "Call %s: %.1fs, %d turns, %d LLM requests, %.0fs streamed to ASR "
                        "(%.0f%% silence, %.0fs withheld), %d TTS characters",
                        outcome.call_id,
                        usage.duration_seconds,
                        usage.turns,
                        usage.llm_requests,
                        usage.asr_stream_audio_seconds,
                        usage.asr_silence_share * 100,
                        usage.asr_stream_withheld_seconds,
                        usage.tts_characters,
                    )

    async def shutdown(self) -> None:
        """Stop admissions, cancel active calls, and await their bounded cleanup."""
        self._closing = True
        current = asyncio.current_task()
        tasks = [task for task in self._tasks if task is not current]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def get_outcome(self, call_id: str) -> Optional[CallOutcome]:
        """Read a finalized result for cancellation handling or duplicate delivery."""
        async with asyncio.timeout(self._settings.persistence_timeout_seconds):
            return await self._outcomes.get(call_id)
