"""Behavioral tests for lifecycle, isolation, failure, and cancellation."""

import asyncio
import unittest
from typing import AsyncGenerator, Optional, Sequence

from voice_agent.calls.agent_manager import AgentManager
from voice_agent.calls.human_manager import HumanCallManager
from voice_agent.config import Settings
from voice_agent.orchestration.orchestrator import Orchestrator
from voice_agent.providers.factory import Providers
from voice_agent.shared.errors import CapacityExceeded, DuplicateCall
from voice_agent.shared.models import (
    Audio,
    CallerInput,
    CallOutcome,
    CallRequest,
    CallSession,
    CallStatus,
    Message,
    SessionResult,
    Transcript,
)
from voice_agent.shared.ports import CallTransport, ToolGate
from voice_agent.storage.memory import MemoryOutcomeRepository, MemorySessionStore
from voice_agent.storage.serialization import decode_outcome, encode_outcome
from voice_agent.transports.scripted import ScriptedTransport


class FakeASR:
    async def transcribe(self, audio: Audio, language: str = "unknown") -> Transcript:
        return Transcript("recognized caller", "en-IN")


class EchoLLM:
    def __init__(self) -> None:
        self.closed = 0
        self.gate: Optional[ToolGate] = None

    async def stream(
        self, messages: Sequence[Message], gate: Optional[ToolGate] = None
    ) -> AsyncGenerator[str, None]:
        self.gate = gate
        try:
            await asyncio.sleep(0)
            yield messages[-1].content + ". "
            yield "Thank you."
        finally:
            self.closed += 1


class FakeTTS:
    async def synthesize(self, text: str, language: str) -> AsyncGenerator[Audio, None]:
        yield Audio(b"\x00\x00" * 100)


class BlockingTransport(ScriptedTransport):
    def __init__(self) -> None:
        super().__init__([])
        self.receiving = asyncio.Event()

    async def receive(self) -> Optional[CallerInput]:
        self.receiving.set()
        await asyncio.Event().wait()
        return None


class FailingRepository(MemoryOutcomeRepository):
    async def finish(self, outcome: CallOutcome) -> None:
        raise OSError("database unavailable")


class DelayedRepository(MemoryOutcomeRepository):
    def __init__(self) -> None:
        super().__init__()
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def finish(self, outcome: CallOutcome) -> None:
        self.entered.set()
        await self.release.wait()
        await super().finish(outcome)


class DelayedAdmission(MemoryOutcomeRepository):
    def __init__(self) -> None:
        super().__init__()
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def begin(self, session: CallSession) -> bool:
        result = await super().begin(session)
        self.entered.set()
        await self.release.wait()
        return result


class HumanGateway:
    async def handle(self, session: CallSession, transport: CallTransport) -> SessionResult:
        return SessionResult(disposition="human_callback_scheduled", summary="Human disposition")


class CallTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.settings = Settings(max_calls=2, usage_log_dir="")
        self.sessions = MemorySessionStore()
        self.outcomes = MemoryOutcomeRepository()
        self.llm = EchoLLM()
        self.orchestrator = Orchestrator(Providers(FakeASR(), self.llm, FakeTTS()), self.settings)
        self.manager = AgentManager(self.sessions, self.outcomes, self.orchestrator, self.settings)

    @staticmethod
    def request(call_id: str = "one") -> CallRequest:
        return CallRequest(call_id, "account", "A trusted prompt")

    async def test_parallel_sessions_have_isolated_history_and_durable_results(self) -> None:
        first = ScriptedTransport([CallerInput(text="first")])
        second = ScriptedTransport([CallerInput(text="second")])
        results = await asyncio.gather(
            self.manager.run(self.request("one"), first),
            self.manager.run(self.request("two"), second),
        )
        # One segment, not one per sentence: a short reply is spoken as a single
        # continuous line, because splitting it puts a round trip of silence in the
        # middle of it. See SentenceBuffer's min_chars.
        self.assertEqual(first.text, ["first. Thank you."])
        self.assertEqual(second.text, ["second. Thank you."])
        self.assertEqual(len(self.outcomes.outcomes), 2)
        self.assertTrue(all(r.status is CallStatus.COMPLETED for r in results))
        self.assertTrue(first.closed and second.closed)
        self.assertIsNone(await self.sessions.get("one"))
        self.assertEqual(self.manager.active_calls, 0)

    async def test_a_case_id_survives_into_the_committed_outcome(self) -> None:
        request = CallRequest("one", "account", "A trusted prompt", case_id="AXIS-2024-7781")
        outcome = await self.manager.run(request, ScriptedTransport([CallerInput(text="hi")]))
        self.assertEqual(outcome.case_id, "AXIS-2024-7781")
        self.assertEqual(decode_outcome(encode_outcome(outcome)).case_id, "AXIS-2024-7781")

    async def test_two_attempts_on_one_case_both_commit(self) -> None:
        for call_id in ("one", "two"):
            outcome = await self.manager.run(
                CallRequest(call_id, "account", "A trusted prompt", case_id="AXIS-77"),
                ScriptedTransport([CallerInput(text="hi")]),
            )
            self.assertEqual(outcome.case_id, "AXIS-77")
        self.assertEqual(len(self.outcomes.outcomes), 2, "A case is not an attempt ID")

    async def test_gated_actions_reach_the_outcome_and_no_gate_exists_without_a_policy(
        self,
    ) -> None:
        transport = ScriptedTransport([CallerInput(text="hi")])
        outcome = await self.manager.run(self.request(), transport)
        # This orchestrator has no PersonaService, so the model is offered no actions.
        self.assertIsNone(self.llm.gate)
        self.assertEqual(outcome.tool_calls, ())

    async def test_a_policy_equipped_orchestrator_offers_the_model_gated_actions(self) -> None:
        from voice_agent.personas.assessment import LocalTurnAnalyzer
        from voice_agent.personas.evidence import LocalEvidenceStore
        from voice_agent.personas.models import AccountEvidence
        from voice_agent.personas.service import PersonaService

        personas = PersonaService(
            LocalTurnAnalyzer(),
            LocalEvidenceStore({"account": AccountEvidence(account_id="account", dpd=120)}),
        )
        manager = AgentManager(
            self.sessions,
            self.outcomes,
            Orchestrator(Providers(FakeASR(), self.llm, FakeTTS()), self.settings, personas),
            self.settings,
        )
        await manager.run(self.request(), ScriptedTransport([CallerInput(text="how do I pay?")]))
        self.assertIsNotNone(self.llm.gate)
        self.assertIn(
            "send_payment_link",
            [schema["function"]["name"] for schema in self.llm.gate.schemas],
        )

    async def test_audio_reaches_asr_and_tts(self) -> None:
        transport = ScriptedTransport([CallerInput(audio=Audio(b"\0\0" * 512))], True)
        result = await self.manager.run(self.request(), transport)
        self.assertIs(result.status, CallStatus.COMPLETED)
        self.assertEqual(transport.text[0], "recognized caller. Thank you.")
        self.assertEqual(len(transport.audio), 1)

    async def test_duplicate_id_is_rejected_without_taking_transport(self) -> None:
        await self.manager.run(self.request(), ScriptedTransport([]))
        duplicate = ScriptedTransport([])
        with self.assertRaises(DuplicateCall):
            await self.manager.run(self.request(), duplicate)
        self.assertFalse(duplicate.closed)

    async def test_capacity_is_bounded_and_shutdown_drains_calls(self) -> None:
        first, second = BlockingTransport(), BlockingTransport()
        tasks = [
            asyncio.create_task(self.manager.run(self.request("one"), first)),
            asyncio.create_task(self.manager.run(self.request("two"), second)),
        ]
        await asyncio.gather(first.receiving.wait(), second.receiving.wait())
        with self.assertRaises(CapacityExceeded):
            await self.manager.run(self.request("three"), ScriptedTransport([]))
        await self.manager.shutdown()
        self.assertTrue(all(task.cancelled() for task in tasks))
        self.assertTrue(
            all(r.status is CallStatus.CANCELLED for r in self.outcomes.outcomes.values())
        )
        self.assertTrue(first.closed and second.closed)
        self.assertEqual(self.manager.active_calls, 0)

    async def test_timeout_records_failure_and_closes_transport(self) -> None:
        settings = Settings(call_timeout_seconds=0.02, usage_log_dir="")
        manager = AgentManager(self.sessions, self.outcomes, self.orchestrator, settings)
        transport = BlockingTransport()
        result = await manager.run(self.request(), transport)
        self.assertIs(result.status, CallStatus.FAILED)
        self.assertEqual(result.error_code, "TimeoutError")
        self.assertTrue(transport.closed)

    async def test_database_failure_retains_recoverable_terminal_snapshot(self) -> None:
        manager = AgentManager(self.sessions, FailingRepository(), self.orchestrator, self.settings)
        transport = ScriptedTransport([])
        with self.assertRaises(OSError):
            await manager.run(self.request(), transport)
        payload = await self.sessions.get("one")
        self.assertIsNotNone(payload)
        self.assertIs(decode_outcome(payload).status, CallStatus.COMPLETED)
        self.assertTrue(transport.closed)

    async def test_cancellation_during_commit_waits_for_owned_finalizer(self) -> None:
        repository = DelayedRepository()
        manager = AgentManager(self.sessions, repository, self.orchestrator, self.settings)
        transport = ScriptedTransport([])
        task = asyncio.create_task(manager.run(self.request(), transport))
        await repository.entered.wait()
        task.cancel()
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        repository.release.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertIn("one", repository.outcomes)
        self.assertTrue(transport.closed)

    async def test_cancellation_during_admission_still_finalizes_admitted_id(self) -> None:
        repository = DelayedAdmission()
        manager = AgentManager(self.sessions, repository, self.orchestrator, self.settings)
        transport = ScriptedTransport([])
        task = asyncio.create_task(manager.run(self.request(), transport))
        await repository.entered.wait()
        task.cancel()
        repository.release.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertIs(repository.outcomes["one"].status, CallStatus.CANCELLED)
        self.assertTrue(transport.closed)

    async def test_transport_failure_closes_model_generator(self) -> None:
        class BrokenTransport(ScriptedTransport):
            async def send_text(self, text: str) -> None:
                raise ConnectionError("disconnected")

        result = await self.manager.run(
            self.request(), BrokenTransport([CallerInput(text="hello")])
        )
        self.assertIs(result.status, CallStatus.FAILED)
        self.assertEqual(self.llm.closed, 1)

    async def test_human_manager_uses_same_persistence_without_ai(self) -> None:
        manager = HumanCallManager(self.sessions, self.outcomes, HumanGateway(), self.settings)
        outcome = await manager.run(self.request(), ScriptedTransport([]))
        self.assertEqual(outcome.disposition, "human_callback_scheduled")
        self.assertEqual(self.outcomes.outcomes["one"], outcome)
