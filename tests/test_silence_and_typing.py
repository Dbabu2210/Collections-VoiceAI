"""Silence check-ins, the typing sound, and the close after a confirmed promise.

From `output/demo/eae5d7d6a478482d804b9878aaedcf08.json`: a caller who went quiet would
have heard nothing at all, every slow reply was dead air, and a call whose promise had
been confirmed went on repeating "note பண்ணிக்கிட்டேன்" and never hung up. Everything
here runs on fakes; no provider, microphone or speaker is touched.
"""

import asyncio
import unittest
from datetime import timedelta
from decimal import Decimal
from time import monotonic
from typing import AsyncGenerator, Optional, Sequence, Union

import numpy as np

from tools.demo.audio_device import PlaybackBuffer, typing_sound
from voice_agent.config import Settings
from voice_agent.orchestration.orchestrator import Orchestrator
from voice_agent.personas.assessment import LocalTurnAnalyzer
from voice_agent.personas.evidence import LocalEvidenceStore
from voice_agent.personas.models import AccountEvidence, Guidance, PaymentPromise, ToolCall
from voice_agent.personas.service import PersonaService
from voice_agent.personas.spoken import CHECK_INS, NO_ANSWER_CLOSE, PROMISE_NOTED_CLOSE
from voice_agent.providers.factory import Providers
from voice_agent.shared.models import (
    Audio,
    CallerInput,
    CallRequest,
    CallSession,
    Message,
    PartialTranscript,
    Role,
    SpeechStarted,
    Transcript,
    utc_now,
)
from voice_agent.shared.ports import ToolGate
from voice_agent.transports.scripted import ScriptedTransport


class FakeASR:
    async def transcribe(self, audio: Audio, language: str = "unknown") -> Transcript:
        return Transcript("", "unknown")


class ReplyLLM:
    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay

    async def stream(
        self, messages: Sequence[Message], gate: Optional[ToolGate] = None
    ) -> AsyncGenerator[str, None]:
        await asyncio.sleep(self.delay)
        yield "Reply. "


class FakeTTS:
    async def synthesize(self, text: str, language: str) -> AsyncGenerator[Audio, None]:
        yield Audio(b"\0\0" * 160)


class QueueTransport(ScriptedTransport):
    """Caller events on demand; an empty queue is a caller saying nothing, not an end."""

    def __init__(self, sound: bool = False) -> None:
        super().__init__([], wants_audio=True)
        self.events: asyncio.Queue[Optional[Union[CallerInput, SpeechStarted]]] = asyncio.Queue()
        self.sound = sound
        self.interruptions = 0

    async def receive(self) -> Optional[Union[CallerInput, SpeechStarted]]:
        return await self.events.get()

    async def interrupt(self) -> None:
        self.interruptions += 1

    async def set_thinking(self, active: bool) -> bool:
        await super().set_thinking(active)
        return self.sound and active


class HeldTransport(QueueTransport):
    """Playback that stays audible until released, so speech can land on top of it."""

    def __init__(self) -> None:
        super().__init__()
        self.playing = asyncio.Event()
        self.release = asyncio.Event()

    async def send_audio(self, audio: Audio) -> None:
        self.playing.set()
        await self.release.wait()
        await super().send_audio(audio)


class SoundScriptedTransport(ScriptedTransport):
    """A scripted call whose transport does have a typing sound to play."""

    async def set_thinking(self, active: bool) -> bool:
        await super().set_thinking(active)
        return active


class StubPersonas:
    """The policy half of the orchestrator, reduced to one fixed answer."""

    def __init__(self, guidance: Guidance, gate: Optional[ToolGate] = None) -> None:
        self.guidance = guidance
        self.gate = gate

    async def guide(self, session: CallSession) -> Guidance:
        return self.guidance

    def actions(self, session: CallSession) -> Optional[ToolGate]:
        return self.gate


async def wait_for_text(transport: ScriptedTransport, count: int, timeout: float = 2.0) -> None:
    async def until() -> None:
        while len(transport.text) < count:
            await asyncio.sleep(0.005)

    await asyncio.wait_for(until(), timeout)


def engine(settings: Settings, llm: Optional[ReplyLLM] = None, personas: object = None) -> Orchestrator:
    providers = Providers(FakeASR(), llm or ReplyLLM(), FakeTTS())
    return Orchestrator(providers, settings, personas)  # type: ignore[arg-type]


class CheckInTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_silent_caller_is_checked_on_twice_and_then_the_call_closes(self) -> None:
        session = CallSession(
            CallRequest("one", "account", "prompt", language="ta-IN", opening="Hello.")
        )
        transport = QueueTransport()
        result = await asyncio.wait_for(
            engine(Settings(idle_prompt_seconds=0.05)).run(session, transport), 2
        )
        self.assertEqual(
            transport.text,
            ["Hello.", CHECK_INS[0]["ta-IN"], CHECK_INS[1]["ta-IN"], NO_ANSWER_CLOSE["ta-IN"]],
        )
        # Worded differently each time: the same sentence twice sounds automated.
        self.assertNotEqual(CHECK_INS[0]["ta-IN"], CHECK_INS[1]["ta-IN"])
        self.assertEqual(result.disposition, "no_answer")

    async def test_the_count_starts_again_once_the_caller_speaks(self) -> None:
        session = CallSession(CallRequest("one", "account", "prompt", language="en-IN"))
        transport = QueueTransport()
        task = asyncio.create_task(engine(Settings(idle_prompt_seconds=0.05)).run(session, transport))
        try:
            await wait_for_text(transport, 1)
            await transport.events.put(CallerInput(text="yes I am here"))
            await wait_for_text(transport, 3)
            self.assertEqual(
                transport.text[:3], [CHECK_INS[0]["en-IN"], "Reply.", CHECK_INS[0]["en-IN"]]
            )
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_no_check_in_talks_over_a_caller_who_has_started_speaking(self) -> None:
        session = CallSession(CallRequest("one", "account", "prompt", language="en-IN"))
        transport = QueueTransport()
        task = asyncio.create_task(engine(Settings(idle_prompt_seconds=0.2)).run(session, transport))
        try:
            await transport.events.put(SpeechStarted())
            await asyncio.sleep(0.35)
            self.assertEqual(transport.text, [])
            # An onset that never became words was noise, so the check-in still comes.
            await wait_for_text(transport, 1)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_no_check_in_while_an_utterance_is_still_arriving(self) -> None:
        session = CallSession(CallRequest("one", "account", "prompt", language="en-IN"))
        transport = QueueTransport()
        task = asyncio.create_task(engine(Settings(idle_prompt_seconds=0.1)).run(session, transport))
        try:
            await transport.events.put(CallerInput(text="first part", continues=True))
            await asyncio.sleep(0.3)
            self.assertEqual(transport.text, [])
            await transport.events.put(CallerInput(text="second part"))
            await wait_for_text(transport, 1)
            self.assertEqual(transport.text[0], "Reply.")
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_no_check_in_while_the_caller_is_still_talking(self) -> None:
        # From output/demo/32e6a3a802834e3db36bfc884c04c58c.json: "are you still on the
        # call?" played over a caller mid-way through a long sentence. The window is
        # measured from the last words heard, so talking for longer than it is fine.
        session = CallSession(CallRequest("one", "account", "prompt", language="ta-IN"))
        transport = QueueTransport()
        task = asyncio.create_task(engine(Settings(idle_prompt_seconds=0.1)).run(session, transport))
        try:
            await transport.events.put(SpeechStarted())
            words = ""
            # Half a second of speech: past the plain window and the onset's longer one.
            for word in ("சார்", "நான்", "already", "உங்க", "Axis", "Bank", "employee") * 2:
                await asyncio.sleep(0.04)
                words = (words + " " + word).strip()
                await transport.events.put(PartialTranscript(words))
            self.assertEqual(transport.text, [])
            await transport.events.put(CallerInput(text=words))
            await wait_for_text(transport, 1)
            self.assertEqual(transport.text[0], "Reply.")
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_silence_after_the_last_words_still_gets_its_check_in(self) -> None:
        session = CallSession(CallRequest("one", "account", "prompt", language="en-IN"))
        transport = QueueTransport()
        task = asyncio.create_task(engine(Settings(idle_prompt_seconds=0.1)).run(session, transport))
        try:
            await transport.events.put(PartialTranscript("hello"))
            await wait_for_text(transport, 1)
            self.assertEqual(transport.text[0], CHECK_INS[0]["en-IN"])
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_a_partial_neither_cancels_a_reply_nor_becomes_a_turn(self) -> None:
        session = CallSession(
            CallRequest("one", "account", "prompt", language="en-IN", opening="Hello.")
        )
        transport = HeldTransport()
        task = asyncio.create_task(engine(Settings(idle_prompt_seconds=0)).run(session, transport))
        try:
            await asyncio.wait_for(transport.playing.wait(), 2)
            await transport.events.put(PartialTranscript("hello"))
            await asyncio.sleep(0.05)
            self.assertEqual(transport.interruptions, 0)
            transport.release.set()
            await wait_for_text(transport, 1)
            await asyncio.sleep(0.05)
            self.assertEqual(transport.text, ["Hello."])
            self.assertFalse(any(message.role is Role.USER for message in session.messages))
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_no_check_in_while_a_slow_reply_is_being_worked_out(self) -> None:
        session = CallSession(CallRequest("one", "account", "prompt", language="en-IN"))
        transport = QueueTransport()
        orchestrator = engine(Settings(idle_prompt_seconds=0.05), ReplyLLM(delay=0.3))
        task = asyncio.create_task(orchestrator.run(session, transport))
        try:
            await transport.events.put(CallerInput(text="hi"))
            await wait_for_text(transport, 1)
            self.assertEqual(transport.text[0], "Reply.")
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_speaking_over_a_check_in_cancels_it(self) -> None:
        session = CallSession(CallRequest("one", "account", "prompt", language="en-IN"))
        transport = HeldTransport()
        task = asyncio.create_task(engine(Settings(idle_prompt_seconds=0.05)).run(session, transport))
        try:
            await asyncio.wait_for(transport.playing.wait(), 2)
            await transport.events.put(SpeechStarted())
            for _ in range(200):
                if transport.interruptions:
                    break
                await asyncio.sleep(0.005)
            self.assertGreater(transport.interruptions, 0)
            transport.release.set()
            await transport.events.put(CallerInput(text="yes"))
            await wait_for_text(transport, 1)
            self.assertEqual(transport.text[0], "Reply.")
            self.assertEqual(session.interrupted_turns, 1)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_zero_seconds_never_checks_in(self) -> None:
        session = CallSession(CallRequest("one", "account", "prompt", language="en-IN"))
        transport = QueueTransport()
        task = asyncio.create_task(engine(Settings(idle_prompt_seconds=0)).run(session, transport))
        try:
            await asyncio.sleep(0.2)
            self.assertEqual(transport.text, [])
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


class TypingCueTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_slow_reply_is_typed_under_and_a_fast_one_is_not(self) -> None:
        settings = Settings(idle_prompt_seconds=0, thinking_sound_delay_seconds=0.05)
        fast = ScriptedTransport([CallerInput(text="hi")], wants_audio=True)
        await engine(settings).run(CallSession(CallRequest("one", "account", "prompt")), fast)
        self.assertEqual(fast.thinking, [])
        slow = ScriptedTransport([CallerInput(text="hi")], wants_audio=True)
        await engine(settings, ReplyLLM(delay=0.25)).run(
            CallSession(CallRequest("two", "account", "prompt")), slow
        )
        self.assertEqual(slow.thinking, [True, False])
        self.assertEqual(slow.text, ["Reply."])

    async def test_an_action_is_typed_under_while_it_runs(self) -> None:
        transport = ScriptedTransport([CallerInput(text="did my payment arrive")], wants_audio=True)

        class LookupGate:
            schemas = ()
            seen: list = []

            def begin_round(self) -> bool:
                return True

            async def execute(self, call: ToolCall) -> str:
                LookupGate.seen = list(transport.thinking)
                return "{}"

        class ActingLLM:
            async def stream(
                self, messages: Sequence[Message], gate: Optional[ToolGate] = None
            ) -> AsyncGenerator[str, None]:
                assert gate is not None and gate.begin_round()
                await gate.execute(ToolCall("t1", "check_payment", "{}"))
                yield "Checked. "

        personas = StubPersonas(Guidance(""), LookupGate())
        settings = Settings(idle_prompt_seconds=0, thinking_sound_delay_seconds=5)
        orchestrator = Orchestrator(Providers(FakeASR(), ActingLLM(), FakeTTS()), settings, personas)  # type: ignore[arg-type]
        await orchestrator.run(CallSession(CallRequest("one", "account", "prompt")), transport)
        self.assertEqual(LookupGate.seen, [True])
        self.assertEqual(transport.thinking, [True, False])
        self.assertEqual(transport.text, ["Checked."])

    async def test_the_note_is_typed_between_the_two_lines_only_when_there_is_a_sound(
        self,
    ) -> None:
        guidance = Guidance(
            "", terminal=True, spoken_override="I'll note that down.", then_note="Take care!"
        )
        settings = Settings(idle_prompt_seconds=0, note_typing_seconds=0.3)
        for transport, pauses in (
            (ScriptedTransport([CallerInput(text="yes")], wants_audio=True), False),
            (SoundScriptedTransport([CallerInput(text="yes")], wants_audio=True), True),
        ):
            with self.subTest(sound=pauses):
                started = monotonic()
                await engine(settings, personas=StubPersonas(guidance)).run(
                    CallSession(CallRequest("one", "account", "prompt")), transport
                )
                elapsed = monotonic() - started
                self.assertEqual(transport.text, ["I'll note that down.", "Take care!"])
                self.assertEqual(transport.thinking, [True, False])
                if pauses:
                    self.assertGreaterEqual(elapsed, 0.3)
                else:
                    # Silence between two lines is dead air, not somebody writing.
                    self.assertLess(elapsed, 0.25)


class PresenceAndCloseTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        evidence = AccountEvidence(
            account_id="sample",
            last_four="1234",
            dpd=60,
            outstanding_amount=Decimal("5000"),
            source="test fixture",
        )
        self.service = PersonaService(LocalTurnAnalyzer(), LocalEvidenceStore({"sample": evidence}))

    @staticmethod
    def read_back_pending() -> CallSession:
        session = CallSession(CallRequest("call", "sample", "Test policy", language="ta-IN"))
        state = session.conversation
        state.pending_promise = PaymentPromise(Decimal("500"), utc_now().date() + timedelta(days=7))
        state.proposed_amount = Decimal("500")
        state.promise_read_back = True
        session.messages.append(
            Message(
                Role.ASSISTANT,
                "அப்புறம் four thousand, five hundred rupees பாக்கி இருக்கும். "
                "five hundred rupees கட்டுவீங்க, சரியா?",
            )
        )
        return session

    async def test_a_yes_to_are_you_there_is_not_a_yes_to_the_read_back(self) -> None:
        session = self.read_back_pending()
        session.messages.append(Message(Role.ASSISTANT, CHECK_INS[0]["ta-IN"]))
        session.conversation.presence_check = True
        session.messages.append(Message(Role.USER, "ஆமா இருக்கேன்"))
        guidance = await self.service.guide(session)
        self.assertIsNone(session.conversation.confirmed_promise)
        # The read-back is put again, and the check-in is not mistaken for the question.
        assert guidance.spoken_override is not None
        self.assertTrue(guidance.spoken_override.startswith("சரி. "))
        self.assertTrue(guidance.spoken_override.endswith("five hundred rupees கட்டுவீங்க, சரியா?"))
        self.assertFalse(session.conversation.presence_check)
        # Asked again, the same "ஆமா" now answers the read-back and confirms it.
        session.messages.append(Message(Role.ASSISTANT, guidance.spoken_override))
        session.messages.append(Message(Role.USER, "ஆமா"))
        await self.service.guide(session)
        self.assertIsNotNone(session.conversation.confirmed_promise)

    async def test_a_confirmed_promise_is_noted_and_the_call_ends(self) -> None:
        session = self.read_back_pending()
        session.messages.append(Message(Role.USER, "சரி okay கட்ட முடியும்னு நினைக்கிறேன்"))
        guidance = await self.service.guide(session)
        self.assertIsNotNone(session.conversation.confirmed_promise)
        self.assertTrue(guidance.terminal)
        assert guidance.spoken_override is not None
        self.assertIn("note பண்ணிக்கறேன்", guidance.spoken_override)
        self.assertEqual(guidance.then_note, PROMISE_NOTED_CLOSE["ta-IN"])
        self.assertEqual(session.conversation.disposition, "promise_to_pay_confirmed")

    async def test_a_yes_that_also_asks_something_is_answered_before_the_close(self) -> None:
        # From output/demo/0a515d30…json: yes, and what happens if I don't pay? The fixed
        # "I'll note that down" answered neither, and the call hung up on the question.
        session = self.read_back_pending()
        session.messages.append(
            Message(
                Role.USER,
                "ஆமாம் sir, I think அது பண்ண முடியும்னு நினைக்கிறேன். "
                "அப்படி பண்ணலைன்னா என்ன sir ஆகும்?",
            )
        )
        guidance = await self.service.guide(session)
        self.assertIsNotNone(session.conversation.confirmed_promise)
        self.assertEqual(session.conversation.disposition, "promise_to_pay_confirmed")
        self.assertTrue(guidance.terminal)
        # The model speaks this turn: the answer first, then the commitment, then the close.
        self.assertIsNone(guidance.spoken_override)
        self.assertIsNone(guidance.then_note)
        turn = guidance.turn
        answer = turn.index("They asked you something")
        commitment = turn.index("They confirmed five hundred rupees by ")
        self.assertLess(answer, commitment)
        self.assertLess(commitment, turn.index("End the call after this reply"))

    async def test_a_thank_you_after_the_promise_closes_instead_of_offering_help(self) -> None:
        session = self.read_back_pending()
        session.messages.append(Message(Role.USER, "சரி okay கட்ட முடியும்னு நினைக்கிறேன்"))
        await self.service.guide(session)
        session.messages.append(Message(Role.ASSISTANT, "சூப்பர், நன்றி! இத நான் note பண்ணிக்கறேன்."))
        session.messages.append(Message(Role.USER, "Okay, Thank you."))
        guidance = await self.service.guide(session)
        self.assertTrue(guidance.terminal)
        self.assertEqual(guidance.spoken_override, PROMISE_NOTED_CLOSE["ta-IN"])
        self.assertEqual(session.conversation.disposition, "promise_to_pay_confirmed")


class TypingBedTests(unittest.TestCase):
    BED = b"\x00\x10" * 4000  # every sample 4096

    def test_the_bed_fills_only_the_silence_and_never_the_agent(self) -> None:
        buffer = PlaybackBuffer(64)
        buffer.load_bed(self.BED, 1.0)
        self.assertTrue(buffer.start_bed())
        buffer.write(b"\x01\x00" * 8, buffer.generation)
        out = buffer.read(4000)
        self.assertEqual(out[:16], b"\x01\x00" * 8)
        tail = np.frombuffer(out[16:], dtype="<i2")
        # Faded in, never switched on at full volume.
        self.assertLess(tail[0], 100)
        self.assertEqual(tail[-1], 4096)

    def test_a_stopped_bed_fades_out_and_an_interrupt_silences_it_at_once(self) -> None:
        buffer = PlaybackBuffer(64)
        buffer.load_bed(self.BED, 1.0)
        buffer.start_bed()
        buffer.read(4000)
        buffer.stop_bed()
        faded = np.frombuffer(buffer.read(4000), dtype="<i2")
        self.assertGreater(faded[0], 4000)
        self.assertEqual(faded[-1], 0)
        self.assertEqual(buffer.read(8), b"\0" * 8)
        buffer.start_bed()
        buffer.read(4000)
        buffer.clear()
        self.assertEqual(buffer.read(8), b"\0" * 8)

    def test_the_bed_does_not_hold_the_echo_guard_open(self) -> None:
        # A caller who talks over the typing must still be heard.
        buffer = PlaybackBuffer(64)
        buffer.load_bed(self.BED, 1.0)
        buffer.start_bed()
        buffer.read(4000)
        self.assertFalse(buffer.sounded_within(10))

    def test_with_no_sound_loaded_nothing_plays(self) -> None:
        buffer = PlaybackBuffer(64)
        self.assertFalse(buffer.start_bed())
        self.assertEqual(buffer.read(8), b"\0" * 8)

    def test_the_bundled_typing_sound_plays_on_the_demo_device(self) -> None:
        audio = typing_sound()
        self.assertEqual(audio.sample_rate, 16000)
        self.assertGreater(audio.duration_seconds, 1)


if __name__ == "__main__":
    unittest.main()
