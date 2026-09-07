"""Per-call interruption and language-aware audio without real devices or APIs."""

import asyncio
import unittest
from contextlib import asynccontextmanager
from typing import AsyncGenerator, AsyncIterator, List, Optional, Sequence, Union

from voice_agent.config import Settings
from voice_agent.orchestration.orchestrator import Orchestrator
from voice_agent.providers.factory import Providers
from voice_agent.shared.models import (
    Audio,
    CallerInput,
    CallRequest,
    CallSession,
    Message,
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
