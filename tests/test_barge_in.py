"""Per-call interruption and language-aware audio without real devices or APIs."""

import asyncio
import unittest
from contextlib import asynccontextmanager
from typing import AsyncGenerator, AsyncIterator, List, Optional, Sequence, Union

from tools.demo.realtime_transport import RealtimeMicrophoneTransport
from voice_agent.config import Settings
from voice_agent.orchestration.orchestrator import Orchestrator
from voice_agent.providers.factory import Providers
from voice_agent.shared.errors import ProviderError
from voice_agent.shared.models import (
    Audio,
    CallerInput,
    CallRequest,
    CallSession,
    Message,
    PartialTranscript,
    SpeechStarted,
    Transcript,
)
from voice_agent.shared.ports import ToolGate
from voice_agent.transports.scripted import ScriptedTransport


class FakeASR:
    async def transcribe(self, audio: Audio, language: str = "unknown") -> Transcript:
        assert language == "unknown"
        return Transcript("தமிழில் பதில்", "ta-IN", 0.9)


class FakeLLM:
    async def stream(
        self, messages: Sequence[Message], gate: Optional[ToolGate] = None
    ) -> AsyncGenerator[str, None]:
        yield messages[-1].content + ". "


class FakeTTS:
    def __init__(self) -> None:
        self.languages = []

    async def synthesize(self, text: str, language: str) -> AsyncGenerator[Audio, None]:
        self.languages.append(language)
        yield Audio(b"\0\0" * 512)


class EventTransport(ScriptedTransport):
    def __init__(self) -> None:
        super().__init__([], wants_audio=True)
        self.events: asyncio.Queue[Optional[Union[CallerInput, SpeechStarted]]] = asyncio.Queue()
        self.playing = asyncio.Event()
        self.release = asyncio.Event()
        self.interruptions = 0
        self.drains = 0

    async def receive(self) -> Optional[Union[CallerInput, SpeechStarted]]:
        return await self.events.get()

    async def send_audio(self, audio: Audio) -> None:
        self.playing.set()
        await self.release.wait()
        await super().send_audio(audio)

    async def interrupt(self) -> None:
        self.interruptions += 1

    async def drain(self) -> None:
        self.drains += 1


class BargeInTests(unittest.IsolatedAsyncioTestCase):
    async def test_barge_in_cancels_only_own_call_and_keeps_new_utterance(self) -> None:
        engine = Orchestrator(Providers(FakeASR(), FakeLLM(), FakeTTS()), Settings())
        first, second = EventTransport(), EventTransport()
        one = CallSession(CallRequest("one", "account", "prompt"))
        two = CallSession(CallRequest("two", "account", "prompt"))
        tasks = [
            asyncio.create_task(engine.run(one, first)),
            asyncio.create_task(engine.run(two, second)),
        ]
        try:
            await first.events.put(CallerInput(text="old"))
            await second.events.put(CallerInput(text="other"))
            await asyncio.wait_for(asyncio.gather(first.playing.wait(), second.playing.wait()), 1)
            await first.events.put(SpeechStarted())
            for _ in range(20):
                if first.interruptions:
                    break
                await asyncio.sleep(0.001)
            self.assertGreater(first.interruptions, 0)
            self.assertEqual(second.interruptions, 0)
            first.release.set()
            second.release.set()
            await first.events.put(CallerInput(text="new"))
            await first.events.put(None)
            await second.events.put(None)
            await asyncio.wait_for(asyncio.gather(*tasks), 1)
            self.assertEqual(first.text, ["new."])
            self.assertEqual(second.text, ["other."])
            self.assertEqual(one.interrupted_turns, 1)
            self.assertEqual(two.interrupted_turns, 0)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def test_tamil_detection_drives_reply_and_tts_after_english_opening(self) -> None:
        tts = FakeTTS()
        engine = Orchestrator(Providers(FakeASR(), FakeLLM(), tts), Settings())
        session = CallSession(CallRequest("one", "account", "prompt", opening="Hello."))
        transport = ScriptedTransport([CallerInput(audio=Audio(b"\0\0" * 512))], wants_audio=True)
        await engine.run(session, transport)
        self.assertEqual(tts.languages, ["en-IN", "ta-IN"])
        self.assertEqual(session.language, "ta-IN")

    async def test_long_transcription_chunks_are_one_caller_turn(self) -> None:
        engine = Orchestrator(Providers(FakeASR(), FakeLLM(), FakeTTS()), Settings())
        session = CallSession(CallRequest("one", "account", "prompt"))
        transport = ScriptedTransport(
            [CallerInput(text="first part", continues=True), CallerInput(text="second part")]
        )
        await engine.run(session, transport)
        self.assertEqual(transport.text, ["first part second part."])


class FakeSynthesisStream:
    def __init__(self, owner: "FakeStreamingTTS") -> None:
        self.owner = owner

    async def speak(self, text: str) -> AsyncGenerator[Audio, None]:
        self.owner.spoken.append(text)
        yield Audio(b"\0\0" * 512)


class FakeStreamingTTS:
    """Records every opened socket, its language, and whether it was closed."""

    def __init__(self) -> None:
        self.languages: List[str] = []
        self.spoken: List[str] = []
        self.open_sockets = 0

    @asynccontextmanager
    async def open(self, language: str) -> AsyncIterator[FakeSynthesisStream]:
        self.languages.append(language)
        self.open_sockets += 1
        try:
            yield FakeSynthesisStream(self)
        finally:
            self.open_sockets -= 1


class StreamingSynthesisBargeInTests(unittest.IsolatedAsyncioTestCase):
    async def test_interrupted_segment_is_not_recorded_and_socket_closes(self) -> None:
        tts = FakeStreamingTTS()
        engine = Orchestrator(
            Providers(FakeASR(), FakeLLM(), FakeTTS(), streaming_tts=tts), Settings()
        )
        transport = EventTransport()
        session = CallSession(CallRequest("one", "account", "prompt"))
        task = asyncio.create_task(engine.run(session, transport))
        try:
            await transport.events.put(CallerInput(text="old"))
            await asyncio.wait_for(transport.playing.wait(), 1)
            await transport.events.put(SpeechStarted())
            for _ in range(20):
                if transport.interruptions:
                    break
                await asyncio.sleep(0.001)
            transport.release.set()
            await transport.events.put(CallerInput(text="new"))
            await transport.events.put(None)
            await asyncio.wait_for(task, 1)
            self.assertEqual(transport.text, ["new."], "Cancelled speech is never transcribed")
            self.assertEqual(session.interrupted_turns, 1)
            self.assertEqual(tts.open_sockets, 0, "Barge-in must close the synthesis socket")
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_socket_language_follows_the_detected_caller_language(self) -> None:
        tts = FakeStreamingTTS()
        engine = Orchestrator(
            Providers(FakeASR(), FakeLLM(), FakeTTS(), streaming_tts=tts), Settings()
        )
        session = CallSession(CallRequest("one", "account", "prompt", opening="Hello."))
        transport = ScriptedTransport(
            [
                CallerInput(
                    text="வணக்கம், நான் இப்போது பேசுகிறேன்",
                    transcript=Transcript("வணக்கம், நான் இப்போது பேசுகிறேன்", "ta-IN", 0.9),
                )
            ],
            wants_audio=True,
        )
        await engine.run(session, transport)
        self.assertEqual(tts.languages, ["en-IN", "ta-IN"])
        self.assertEqual(tts.open_sockets, 0)


class ScriptedEvents:
    """A TranscriptionStream whose events() yields a fixed sequence, then ends.

    _receive only consumes events(); feed/set_language are never called here, so the
    transport can be driven without a device, a socket, or PyAudio.
    """

    def __init__(self, events: Sequence[object]) -> None:
        self._events = events

    async def events(self) -> AsyncIterator[object]:
        for event in self._events:
            yield event


class RealtimeBargeInTriggerTests(unittest.IsolatedAsyncioTestCase):
    """The realtime transport decides *when* SpeechStarted reaches the orchestrator."""

    async def _forward(self, events: Sequence[object], **kwargs: object) -> List[object]:
        # _receive never touches the device or recognizer, so both can be None.
        transport = RealtimeMicrophoneTransport(None, None, **kwargs)  # type: ignore[arg-type]
        await transport._receive(ScriptedEvents(events))
        out: List[object] = []
        while not transport._events.empty():
            out.append(transport._events.get_nowait())
        return out

    async def test_barge_in_fires_on_first_real_partial_not_onset(self) -> None:
        final = CallerInput(text="hello there", transcript=Transcript("hello there", "en-IN", 0.9))
        out = await self._forward(
            [SpeechStarted(), PartialTranscript("he"), PartialTranscript("hello"), final]
        )
        # Raw onset is suppressed; exactly one SpeechStarted from the first real partial.
        self.assertEqual(sum(isinstance(event, SpeechStarted) for event in out), 1)
        self.assertIsInstance(out[0], SpeechStarted)
        # The later partial goes through only to say the caller is still talking.
        self.assertEqual(out[1], PartialTranscript("hello"))
        self.assertEqual(out[2], final)
        self.assertEqual(len(out), 3)

    async def test_partials_after_the_barge_in_say_the_caller_is_still_talking(self) -> None:
        final = CallerInput(text="I already told them")
        out = await self._forward(
            [
                SpeechStarted(),
                PartialTranscript("I"),  # below the threshold: neither signal
                PartialTranscript("I already"),  # fires barge-in
                PartialTranscript("I already told"),  # liveness
                PartialTranscript("I already told them"),  # one is already waiting: dropped
                final,
            ]
        )
        self.assertEqual(
            out, [SpeechStarted(), PartialTranscript("I already told"), final]
        )

    async def test_a_consumed_partial_lets_the_next_one_through(self) -> None:
        transport = RealtimeMicrophoneTransport(None, None)  # type: ignore[arg-type]

        class Paced:
            async def events(self) -> AsyncIterator[object]:
                yield PartialTranscript("hello")  # barge-in
                yield PartialTranscript("hello there")  # liveness
                await transport.receive()
                await transport.receive()
                yield PartialTranscript("hello there again")  # the queue is free again

        await transport._receive(Paced())
        self.assertEqual(transport._events.get_nowait(), PartialTranscript("hello there again"))

    async def test_short_partials_below_threshold_do_not_trigger(self) -> None:
        final = CallerInput(text="nope")
        out = await self._forward(
            [SpeechStarted(), PartialTranscript("no"), PartialTranscript("nope"), final],
            barge_in_min_partial_chars=3,
        )
        # "no" (2 chars) is below the threshold; "nope" (4) crosses it.
        self.assertEqual(sum(isinstance(event, SpeechStarted) for event in out), 1)
        self.assertIsInstance(out[0], SpeechStarted)
        self.assertEqual(out[-1], final)

    async def test_onset_trigger_preserved_when_partial_gating_disabled(self) -> None:
        final = CallerInput(text="hello")
        out = await self._forward(
            [SpeechStarted(), PartialTranscript("hello"), final],
            barge_in_on_partial=False,
        )
        # Legacy behaviour: onset is forwarded, and partials only as a sign of speech.
        self.assertIsInstance(out[0], SpeechStarted)
        self.assertEqual(out[1], PartialTranscript("hello"))
        self.assertEqual(out[2], final)
        self.assertEqual(len(out), 3)

    async def test_rearm_only_after_a_final_chunk(self) -> None:
        chunk = CallerInput(text="hello", continues=True)
        first = CallerInput(text="world")
        again = CallerInput(text="again")
        out = await self._forward(
            [
                SpeechStarted(),
                PartialTranscript("hello"),  # fires barge-in #1
                chunk,  # continues=True: does NOT re-arm
                PartialTranscript("world"),  # same utterance, armed is spent -> no fire
                first,  # final: re-arms
                SpeechStarted(),  # new onset, suppressed
                PartialTranscript("again"),  # fires barge-in #2
                again,
            ]
        )
        # SpeechStarted is a field-less frozen dataclass, so instances compare equal;
        # count and position, not identity, are what distinguish the two barge-ins.
        self.assertEqual(
            sum(isinstance(event, SpeechStarted) for event in out),
            2,
            "A continued chunk must not re-arm barge-in",
        )
        self.assertEqual(
            [event for event in out if isinstance(event, CallerInput)], [chunk, first, again]
        )
        self.assertIsInstance(out[0], SpeechStarted)
        # The second barge-in lands immediately after the final chunk re-armed the trigger.
        self.assertIsInstance(out[out.index(first) + 1], SpeechStarted)


class ParallelSocketTests(unittest.IsolatedAsyncioTestCase):
    """The model is asked while the voice socket opens, and nothing is left open."""

    async def test_the_model_request_starts_before_the_socket_finishes_opening(self) -> None:
        asked = asyncio.Event()

        class WatchedLLM:
            async def stream(
                self, messages: Sequence[Message], gate: Optional[ToolGate] = None
            ) -> AsyncGenerator[str, None]:
                asked.set()
                yield "hello. "

        class SlowSocketTTS(FakeStreamingTTS):
            @asynccontextmanager
            async def open(self, language: str) -> AsyncIterator[FakeSynthesisStream]:
                # In the old order the model was only asked once this had returned.
                await asyncio.wait_for(asked.wait(), 1)
                async with FakeStreamingTTS.open(self, language) as stream:
                    yield stream

        tts = SlowSocketTTS()
        engine = Orchestrator(
            Providers(FakeASR(), WatchedLLM(), FakeTTS(), streaming_tts=tts), Settings()
        )
        transport = ScriptedTransport([CallerInput(text="hi")], wants_audio=True)
        await engine.run(CallSession(CallRequest("one", "account", "prompt")), transport)
        self.assertEqual(transport.text, ["hello."])
        self.assertEqual(tts.open_sockets, 0)

    async def test_a_model_error_fails_the_turn_and_closes_the_socket(self) -> None:
        class BrokenLLM:
            async def stream(
                self, messages: Sequence[Message], gate: Optional[ToolGate] = None
            ) -> AsyncGenerator[str, None]:
                yield "partial "
                raise ProviderError("model failed")

        tts = FakeStreamingTTS()
        engine = Orchestrator(
            Providers(FakeASR(), BrokenLLM(), FakeTTS(), streaming_tts=tts), Settings()
        )
        transport = ScriptedTransport([CallerInput(text="hi")], wants_audio=True)
        with self.assertRaises(ProviderError):
            await engine.run(CallSession(CallRequest("one", "account", "prompt")), transport)
        self.assertEqual(tts.open_sockets, 0)
