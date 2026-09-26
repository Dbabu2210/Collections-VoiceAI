"""Real SDK contract tests over MockTransport; no external calls or credentials."""

import asyncio
import base64
import json
import struct
import unittest
from contextlib import asynccontextmanager
from datetime import timedelta
from types import SimpleNamespace
from typing import AsyncIterator, List, Optional
from unittest.mock import patch

import httpx
from sarvamai import AsyncSarvamAI
from sarvamai.speech_to_text_realtime_streaming.socket_client import (
    AsyncSpeechToTextRealtimeStreamingSocketClient,
)
from sarvamai.text_to_speech_streaming.socket_client import (
    AsyncTextToSpeechStreamingSocketClient,
)
from sarvamai.types.audio_output import AudioOutput
from sarvamai.types.audio_output_data import AudioOutputData
from sarvamai.types.error_response import ErrorResponse
from sarvamai.types.error_response_data import ErrorResponseData
from sarvamai.types.event_response import EventResponse
from sarvamai.types.event_response_data import EventResponseData
from sarvamai.types.realtime_audio_input import RealtimeAudioInput
from sarvamai.types.realtime_config_update import RealtimeConfigUpdate
from sarvamai.types.realtime_error import RealtimeError
from sarvamai.types.realtime_session_end import RealtimeSessionEnd
from sarvamai.types.realtime_transcript_final import RealtimeTranscriptFinal
from sarvamai.types.realtime_transcript_partial import RealtimeTranscriptPartial
from sarvamai.types.realtime_vad_speech_start import RealtimeVadSpeechStart

from voice_agent.config import Settings
from voice_agent.personas.actions import MAX_TOOL_ROUNDS, ActionGate
from voice_agent.personas.scheduling import clock, is_working_day, next_working_day
from voice_agent.providers.factory import build_providers
from voice_agent.providers.sarvam import (
    SarvamLanguageModel,
    SarvamSpeechRecognizer,
    SarvamSpeechSynthesizer,
    SarvamStreamingSynthesizer,
    SarvamSynthesisStream,
    SarvamTranscriptionStream,
)
from voice_agent.runtime import AgentRuntime
from voice_agent.shared.audio import SilenceGate, to_wav
from voice_agent.shared.errors import ProviderError
from voice_agent.shared.models import (
    Audio,
    CallerInput,
    CallRequest,
    CallSession,
    Message,
    PartialTranscript,
    Role,
    SpeechStarted,
)
from voice_agent.shared.usage import track_call


def completion_event(
    content: Optional[str] = None,
    finish: Optional[str] = None,
    reasoning: Optional[str] = None,
) -> str:
    """Return a valid SDK completion event for the in-memory transport."""
    return (
        "data: "
        + json.dumps(
            {
                "id": "offline-completion",
                "created": 0,
                "model": "sarvam-105b-conversations",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": content,
                            "reasoning_content": reasoning,
                        },
                        "finish_reason": finish,
                    }
                ],
            },
            ensure_ascii=False,
        )
        + "\n\n"
    )


def tool_call_event(
    name: str, arguments: str = "{}", call_id: str = "call_1", finish: Optional[str] = None
) -> str:
    """Return a completion event carrying one streamed tool-call fragment."""
    return (
        "data: "
        + json.dumps(
            {
                "id": "offline-completion",
                "created": 0,
                "model": "sarvam-105b-conversations",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": call_id,
                                    "type": "function",
                                    "function": {"name": name, "arguments": arguments},
                                }
                            ]
                        },
                        "finish_reason": finish,
                    }
                ],
            }
        )
        + "\n\n"
    )


class SplitStream(httpx.AsyncByteStream):
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for index in range(0, len(self.payload), 3):
            yield self.payload[index : index + 3]

    async def aclose(self) -> None:
        self.closed = True


class SarvamTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.settings = Settings(sarvam_api_key="test-placeholder")
        self.capacity = asyncio.Semaphore(1)

    async def test_split_utf8_sse_emits_content_without_reasoning(self) -> None:
        payload = (
            ": ping\n\n"
            + completion_event(reasoning="private")
            + completion_event(content="வணக்கம்")
            + completion_event(finish="stop")
            + "data: [DONE]\n\n"
        )
        stream = SplitStream(payload.encode())

        def respond(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            self.assertEqual(request.url.path, "/v1/chat/completions")
            self.assertTrue(body["stream"])
            self.assertIsNone(body["reasoning_effort"])
            self.assertEqual(body["model"], "sarvam-105b-conversations")
            return httpx.Response(200, stream=stream)

        async with httpx.AsyncClient(
            base_url="https://test.invalid", transport=httpx.MockTransport(respond)
        ) as http_client:
            client = AsyncSarvamAI(api_subscription_key="offline-test", httpx_client=http_client)
            provider = SarvamLanguageModel(client, self.settings, self.capacity)
            result = [delta async for delta in provider.stream([Message(Role.USER, "hi")])]
        self.assertEqual(result, ["வணக்கம்"])
        self.assertTrue(stream.closed)

    async def test_abrupt_stream_is_not_success(self) -> None:
        async with httpx.AsyncClient(
            base_url="https://test.invalid",
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, content=completion_event(content="hello"))
            ),
        ) as http_client:
            client = AsyncSarvamAI(api_subscription_key="offline-test", httpx_client=http_client)
            provider = SarvamLanguageModel(client, self.settings, self.capacity)
            with self.assertRaises(ProviderError):
                _ = [delta async for delta in provider.stream([])]

    async def test_http_error_does_not_expose_response_body(self) -> None:
        async with httpx.AsyncClient(
            base_url="https://test.invalid",
            transport=httpx.MockTransport(
                lambda request: httpx.Response(403, text="sensitive server response")
            ),
        ) as http_client:
            client = AsyncSarvamAI(api_subscription_key="offline-test", httpx_client=http_client)
            with self.assertRaises(ProviderError) as raised:
                _ = [
                    delta
                    async for delta in SarvamLanguageModel(
                        client, self.settings, self.capacity
                    ).stream([])
                ]
            self.assertNotIn("sensitive", str(raised.exception))

    async def test_tts_decodes_wav_to_pcm_and_checks_request(self) -> None:
        expected = Audio(b"\x01\x00" * 512)

        def respond(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            self.assertEqual(body["language_code"], "hi-IN")
            self.assertEqual(body["output_audio_codec"], "wav")
            self.assertEqual(body["speech_sample_rate"], 16000)
            return httpx.Response(
                200, json={"audios": [base64.b64encode(to_wav(expected)).decode()]}
            )

        async with httpx.AsyncClient(
            base_url="https://test.invalid", transport=httpx.MockTransport(respond)
        ) as http_client:
            client = AsyncSarvamAI(api_subscription_key="offline-test", httpx_client=http_client)
            provider = SarvamSpeechSynthesizer(client, self.settings, self.capacity)
            result = [audio async for audio in provider.synthesize("नमस्ते", "hi-IN")]
        self.assertEqual(result, [expected])

    async def test_asr_uploads_wav_multipart(self) -> None:
        def respond(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.path, "/speech-to-text")
            self.assertIn(b"RIFF", request.content)
            self.assertIn(b"saaras:v3", request.content)
            return httpx.Response(200, json={"transcript": " hello "})

        async with httpx.AsyncClient(
            base_url="https://test.invalid", transport=httpx.MockTransport(respond)
        ) as http_client:
            client = AsyncSarvamAI(api_subscription_key="offline-test", httpx_client=http_client)
            provider = SarvamSpeechRecognizer(client, self.settings, self.capacity)
            result = await provider.transcribe(Audio(b"\0\0" * 512), "en-IN")
            self.assertEqual(result.text, "hello")
            with self.assertRaises(ValueError):
                await provider.transcribe(Audio(b"\0\0" * 16000 * 30), "en-IN")

    async def test_unknown_provider_and_missing_credentials_fail_at_startup(self) -> None:
        async with httpx.AsyncClient() as http_client:
            client = AsyncSarvamAI(api_subscription_key="offline-test", httpx_client=http_client)
            with self.assertRaises(ValueError):
                build_providers(client, Settings())
            with self.assertRaises(ValueError):
                build_providers(client, Settings(asr_provider="unknown", sarvam_api_key="test"))

    async def test_sdk_errors_do_not_retry_or_leak_across_all_operations(self) -> None:
        for status in (403, 429, 500):
            for operation in ("asr", "llm", "tts"):
                with self.subTest(status=status, operation=operation):
                    requests = []

                    def respond(request: httpx.Request) -> httpx.Response:
                        requests.append(request)
                        self.assertEqual(request.headers["api-subscription-key"], "offline-test")
                        return httpx.Response(status, json={"error": "private response"})

                    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
                        sdk = AsyncSarvamAI(api_subscription_key="offline-test", httpx_client=http)
                        providers = build_providers(sdk, self.settings)
                        with self.assertRaises(ProviderError) as raised:
                            if operation == "asr":
                                await providers.asr.transcribe(Audio(b"\0\0" * 512))
                            elif operation == "tts":
                                _ = [
                                    item
                                    async for item in providers.tts.synthesize("வணக்கம்", "ta-IN")
                                ]
                            else:
                                _ = [item async for item in providers.llm.stream([])]
                        self.assertNotIn("private", str(raised.exception))
                        self.assertEqual(len(requests), 1)

    async def test_sdk_stream_closes_on_consumer_interrupt(self) -> None:
        stream = SplitStream(
            (completion_event(content="வணக்கம்") + completion_event(content="hello")).encode()
        )
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=stream))
        ) as http:
            sdk = AsyncSarvamAI(api_subscription_key="offline-test", httpx_client=http)
            reply = SarvamLanguageModel(sdk, self.settings, self.capacity).stream([])
            self.assertEqual(await anext(reply), "வணக்கம்")
            await reply.aclose()
            self.assertTrue(stream.closed)
            self.assertEqual(self.capacity._value, 1)

    async def test_empty_and_truncated_sdk_replies_fail(self) -> None:
        for payload in (
            completion_event(finish="stop") + "data: [DONE]\n\n",
            completion_event(content="hello", finish="length") + "data: [DONE]\n\n",
            completion_event(content="hello") + "data: [DONE]\n\n",
        ):
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(lambda request: httpx.Response(200, content=payload))
            ) as http:
                sdk = AsyncSarvamAI(api_subscription_key="offline-test", httpx_client=http)
                with self.assertRaises(ProviderError):
                    _ = [
                        item
                        async for item in SarvamLanguageModel(
                            sdk, self.settings, self.capacity
                        ).stream([])
                    ]

    async def test_sdk_preserves_detected_language_and_tts_language(self) -> None:
        for language, text in (("ta-IN", "வணக்கம்"), ("en-IN", "hello")):

            def respond(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/speech-to-text":
                    self.assertIn(b"unknown", request.content)
                    return httpx.Response(
                        200,
                        json={
                            "transcript": text,
                            "language_code": language,
                            "language_probability": 0.95,
                        },
                    )
                body = json.loads(request.content)
                self.assertEqual(body["language_code"], language)
                self.assertEqual(body["text"], text)
                return httpx.Response(
                    200,
                    json={
                        "audios": [
                            base64.b64encode(to_wav(Audio(b"\0\0" * 512))).decode(),
                        ]
                    },
                )

            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
                sdk = AsyncSarvamAI(api_subscription_key="offline-test", httpx_client=http)
                providers = build_providers(sdk, self.settings)
                transcript = await providers.asr.transcribe(Audio(b"\0\0" * 512))
                self.assertEqual((transcript.text, transcript.language), (text, language))
                self.assertEqual(transcript.language_confidence, 0.95)
                _ = [audio async for audio in providers.tts.synthesize(transcript.text, language)]

    async def test_runtime_owns_sdk_pool_without_network_on_entry(self) -> None:
        def reject(request: httpx.Request) -> httpx.Response:
            self.fail("Runtime entry must not make requests")

        http = httpx.AsyncClient(transport=httpx.MockTransport(reject))
        with patch("voice_agent.runtime.httpx.AsyncClient", return_value=http):
            async with AgentRuntime(self.settings, ephemeral=True):
                self.assertFalse(http.is_closed)
        self.assertTrue(http.is_closed)


class FakeRealtimeSocket:
    """Stands in for the SDK's realtime ASR socket; no network, real SDK models."""

    def __init__(self, messages: List[object]) -> None:
        self.messages = messages
        self.sent: List[object] = []

    async def __aiter__(self) -> AsyncIterator[object]:
        for message in self.messages:
            yield message

    async def send_realtime_audio_input(self, message: RealtimeAudioInput) -> None:
        self.sent.append(message)

    async def send_realtime_config_update(self, message: RealtimeConfigUpdate) -> None:
        self.sent.append(message)


class FakeSynthesisSocket:
    """Stands in for the SDK's TTS socket; records the send order it was driven with."""

    def __init__(self, messages: List[object]) -> None:
        self.messages = list(messages)
        self.calls: List[str] = []

    async def convert(self, text: str) -> None:
        self.calls.append("convert:" + text)

    async def flush(self) -> None:
        self.calls.append("flush")

    async def __aiter__(self) -> AsyncIterator[object]:
        while self.messages:
            yield self.messages.pop(0)


def audio_chunk(pcm: bytes, content_type: str = "audio/wav") -> AudioOutput:
    """Return one base64 audio frame exactly as the TTS socket delivers it."""
    return AudioOutput(
        data=AudioOutputData(content_type=content_type, audio=base64.b64encode(pcm).decode("ascii"))
    )


class MeteredStreamTests(unittest.IsolatedAsyncioTestCase):
    """What reaches the socket is what is billed, so the gate is applied there."""

    @staticmethod
    def packet(level: int) -> Audio:
        return Audio(struct.pack("<512h", *([level] * 512)))

    async def test_silence_is_neither_sent_nor_counted_as_streamed(self) -> None:
        socket = FakeRealtimeSocket([])
        stream = SarvamTranscriptionStream(socket, SilenceGate(0.8, 0.32))
        with track_call("call") as usage:
            for _ in range(100):
                await stream.feed(self.packet(20))
        self.assertEqual(socket.sent, [])
        self.assertEqual(usage.asr_stream_audio_seconds, 0.0)
        self.assertGreater(usage.asr_stream_withheld_seconds, 2.5)

    async def test_speech_reaches_the_socket_with_its_pre_roll(self) -> None:
        socket = FakeRealtimeSocket([])
        stream = SarvamTranscriptionStream(socket, SilenceGate(0.8, 0.32))
        with track_call("call") as usage:
            for _ in range(30):
                await stream.feed(self.packet(20))
            await stream.feed(self.packet(6000))
        # Eleven packets: ten of pre-roll and the one that opened the gate.
        self.assertEqual(len(socket.sent), 11)
        self.assertAlmostEqual(usage.asr_stream_audio_seconds, 11 * 0.032, places=3)

    async def test_an_ungated_stream_still_sends_every_packet(self) -> None:
        socket = FakeRealtimeSocket([])
        stream = SarvamTranscriptionStream(socket)
        with track_call("call") as usage:
            for _ in range(10):
                await stream.feed(self.packet(20))
        self.assertEqual(len(socket.sent), 10)
        self.assertEqual(usage.asr_stream_withheld_seconds, 0.0)
        self.assertAlmostEqual(usage.asr_stream_silence_seconds, 10 * 0.032, places=3)


class StreamingRecognitionTests(unittest.IsolatedAsyncioTestCase):
    async def test_onset_and_final_transcripts_in_tamil_and_english(self) -> None:
        for text, language in (("வணக்கம்", "ta-IN"), ("hello there", "en-IN")):
            with self.subTest(language=language):
                socket = FakeRealtimeSocket(
                    [
                        RealtimeVadSpeechStart(utterance_idx=0, confidence=0.9),
                        RealtimeTranscriptPartial(utterance_idx=0, text=text[:3]),
                        RealtimeTranscriptFinal(
                            utterance_idx=0,
                            text="  " + text + "  ",
                            language=language,
                            language_confidence=0.95,
                        ),
                        RealtimeSessionEnd(request_id="offline"),
                    ]
                )
                stream = SarvamTranscriptionStream(socket)
                events = [event async for event in stream.events()]
        self.assertIsInstance(events[0], SpeechStarted)
        self.assertIsInstance(events[1], PartialTranscript)
        self.assertEqual(events[2].text, "hello there")
        self.assertEqual(events[2].transcript.language, "en-IN")
        self.assertEqual(events[2].transcript.language_confidence, 0.95)
        self.assertIsNone(events[2].audio)
        self.assertEqual(len(events), 3)
        self.assertNotIsInstance(events[1], CallerInput, "A partial is never a caller turn")

    async def test_empty_final_is_not_a_turn_and_errors_surface(self) -> None:
        quiet = SarvamTranscriptionStream(
            FakeRealtimeSocket([RealtimeTranscriptFinal(utterance_idx=0, text="   ")])
        )
        self.assertEqual([event async for event in quiet.events()], [])
        failing = SarvamTranscriptionStream(
            FakeRealtimeSocket(
                [RealtimeError(code="server_error", is_fatal=True, message="internal detail")]
            )
        )
        with self.assertRaises(ProviderError) as raised:
            _ = [event async for event in failing.events()]
        self.assertNotIn("internal detail", str(raised.exception))

    async def test_non_fatal_error_does_not_end_the_call(self) -> None:
        stream = SarvamTranscriptionStream(
            FakeRealtimeSocket(
                [
                    RealtimeError(code="slow_consumer", is_fatal=False, message="internal detail"),
                    RealtimeTranscriptFinal(utterance_idx=0, text="still here"),
                ]
            )
        )
        with self.assertLogs("voice_agent.providers.sarvam", level="WARNING") as logs:
            events = [event async for event in stream.events()]
        self.assertEqual([event.text for event in events], ["still here"])
        self.assertIn("slow_consumer", logs.output[0])
        self.assertNotIn("internal detail", logs.output[0])

    async def test_audio_is_sent_base64_and_language_can_be_rearmed(self) -> None:
        socket = FakeRealtimeSocket([])
        stream = SarvamTranscriptionStream(socket)
        await stream.feed(Audio(b"\x01\x02" * 8))
        await stream.set_language("ta-IN")
        self.assertEqual(base64.b64decode(socket.sent[0].audio), b"\x01\x02" * 8)
        self.assertEqual(socket.sent[1].language_code, "ta-IN")


class StreamingSynthesisTests(unittest.IsolatedAsyncioTestCase):
    async def test_segment_is_converted_flushed_and_decoded_until_completion(self) -> None:
        socket = FakeSynthesisSocket(
            [
                audio_chunk(to_wav(Audio(b"\x01\x00" * 8))),
                audio_chunk(b"\x02\x00" * 8),
                EventResponse(data=EventResponseData(event_type="final")),
                audio_chunk(b"\xff\x00" * 8),
            ]
        )
        stream = SarvamSynthesisStream(socket, 16000)
        chunks = [audio async for audio in stream.speak("வணக்கம்.")]
        self.assertEqual(socket.calls, ["convert:வணக்கம்.", "flush"])
        # The first chunk carries the RIFF header; later chunks are raw PCM.
        self.assertEqual([chunk.pcm for chunk in chunks], [b"\x01\x00" * 8, b"\x02\x00" * 8])
        self.assertEqual({chunk.sample_rate for chunk in chunks}, {16000})

    async def test_unsupported_codec_and_socket_errors_become_provider_errors(self) -> None:
        wrong = SarvamSynthesisStream(
            FakeSynthesisSocket([audio_chunk(b"\xff\xfb", "audio/mp3")]), 16000
        )
        with self.assertRaises(ProviderError) as codec:
            _ = [audio async for audio in wrong.speak("hello.")]
        self.assertIn("audio/mp3", str(codec.exception))
        failing = SarvamSynthesisStream(
            FakeSynthesisSocket([ErrorResponse(data=ErrorResponseData(message="internal detail"))]),
            16000,
        )
        with self.assertRaises(ProviderError) as raised:
            _ = [audio async for audio in failing.speak("hello.")]
        self.assertNotIn("internal detail", str(raised.exception))

    async def test_oversized_and_empty_segments_are_rejected_before_sending(self) -> None:
        socket = FakeSynthesisSocket([])
        stream = SarvamSynthesisStream(socket, 16000)
        for text in ("   ", "x" * 2501):
            with self.assertRaises(ValueError):
                _ = [audio async for audio in stream.speak(text)]
        self.assertEqual(socket.calls, [])


class StubWebSocket:
    """Minimal websocket double: records sends, replays a scripted server stream."""

    def __init__(self, replies: Optional[List[str]] = None) -> None:
        self.sent: List[str] = []
        self._replies = replies or []

    async def send(self, data: str) -> None:
        self.sent.append(data)

    def __aiter__(self) -> AsyncIterator[str]:
        return self._replay()

    async def _replay(self) -> AsyncIterator[str]:
        for reply in self._replies:
            yield reply


class SynthesisConfigurationTests(unittest.IsolatedAsyncioTestCase):
    """The configuration frame is a wire contract, so assert what is actually sent."""

    async def test_open_sends_every_configured_synthesis_field(self) -> None:
        settings = Settings(
            sarvam_api_key="test-placeholder",
            speaker="priya",
            output_sample_rate=16000,
            tts_codec="wav",
            tts_pace=1.1,
            tts_temperature=0.6,
        )
        socket = StubWebSocket()
        provider = SarvamStreamingSynthesizer(None, settings)  # type: ignore[arg-type]

        @asynccontextmanager
        async def connect(**kwargs: object) -> AsyncIterator[object]:
            yield AsyncTextToSpeechStreamingSocketClient(
                websocket=socket  # type: ignore[arg-type]
            )

        # Patch only the transport, so the provider's real configuration path runs.
        provider._client = SimpleNamespace(  # type: ignore[attr-defined]
            text_to_speech_streaming=SimpleNamespace(connect=connect)
        )
        async with provider.open("ta-IN") as stream:
            self.assertIsInstance(stream, SarvamSynthesisStream)
        sent = json.loads(socket.sent[0])
        self.assertEqual(sent["type"], "config")
        self.assertEqual(sent["data"]["language_code"], "ta-IN")
        self.assertEqual(sent["data"]["output_audio_codec"], "wav")
        self.assertEqual(sent["data"]["speech_sample_rate"], 16000)
        self.assertEqual(sent["data"]["pace"], 1.1)
        # bulbul:v3 supports temperature even though the SDK's configure() helper
        # does not expose it; losing it here means the wire contract regressed.
        self.assertEqual(sent["data"]["temperature"], 0.6)
        self.assertTrue(sent["data"]["enable_preprocessing"])

    async def test_pace_and_temperature_stay_inside_the_model_limits(self) -> None:
        for field, bad in (("tts_pace", 3.0), ("tts_pace", 0.1), ("tts_temperature", 1.5)):
            with self.subTest(field=field, bad=bad):
                with self.assertRaises(ValueError):
                    Settings(**{field: bad})


class RecognitionEventTypeTests(unittest.IsolatedAsyncioTestCase):
    """A partial must arrive as PartialTranscript, never as a bare string."""

    async def test_partials_are_typed_and_never_reach_the_turn_queue(self) -> None:
        frames = [
            json.dumps({"event": "session.begin", "request_id": "r1"}),
            json.dumps({"event": "vad.speech_start", "utterance_idx": 0, "confidence": 0.9}),
            json.dumps({"event": "transcript.partial", "utterance_idx": 0, "text": "வண"}),
            json.dumps(
                {
                    "event": "transcript.final",
                    "utterance_idx": 0,
                    "text": "வணக்கம்",
                    "language": "ta-IN",
                }
            ),
            json.dumps({"event": "session.end", "request_id": "r1"}),
        ]
        socket = AsyncSpeechToTextRealtimeStreamingSocketClient(
            websocket=StubWebSocket(frames)  # type: ignore[arg-type]
        )
        events = [event async for event in SarvamTranscriptionStream(socket).events()]
        self.assertEqual(
            [type(event).__name__ for event in events],
            ["SpeechStarted", "PartialTranscript", "CallerInput"],
        )
        self.assertEqual(events[1].text, "வண")


class ToolLoopTests(unittest.IsolatedAsyncioTestCase):
    """The adapter asks the gate and speaks the result; it never acts on its own."""

    def setUp(self) -> None:
        self.settings = Settings(sarvam_api_key="test-placeholder")
        self.capacity = asyncio.Semaphore(1)
        self.session = CallSession(CallRequest("call", "sample", "Test policy"))
        self.gate = ActionGate(self.session)
        self.requests: List[dict] = []

    def responder(self, *payloads: str):
        """Serve one SSE payload per request, recording each request body."""

        def respond(request: httpx.Request) -> httpx.Response:
            self.requests.append(json.loads(request.content))
            index = min(len(self.requests) - 1, len(payloads) - 1)
            return httpx.Response(200, content=payloads[index])

        return httpx.MockTransport(respond)

    async def run_stream(self, *payloads: str, gate: object = None) -> List[str]:
        async with httpx.AsyncClient(
            base_url="https://test.invalid", transport=self.responder(*payloads)
        ) as http_client:
            client = AsyncSarvamAI(api_subscription_key="offline-test", httpx_client=http_client)
            provider = SarvamLanguageModel(client, self.settings, self.capacity)
            return [
                delta
                async for delta in provider.stream([Message(Role.USER, "how do I pay?")], gate)
            ]

    async def test_a_requested_action_runs_through_the_gate_and_the_reply_continues(self) -> None:
        result = await self.run_stream(
            tool_call_event("send_payment_link", finish="tool_calls"),
            completion_event(content="I've sent the link.") + completion_event(finish="stop"),
            gate=self.gate,
        )
        self.assertEqual(result, ["I've sent the link."])
        self.assertEqual(len(self.requests), 2, "One tool round means exactly two completions")
        self.assertEqual(
            [schema["function"]["name"] for schema in self.requests[0]["tools"]][:1],
            ["send_payment_link"],
        )
        follow_up = self.requests[1]["messages"]
        self.assertEqual(follow_up[-2]["role"], "assistant")
        self.assertEqual(follow_up[-1]["role"], "tool")
        self.assertEqual(follow_up[-1]["tool_call_id"], "call_1")
        self.assertIn("payment_link", follow_up[-1]["content"])
        audit = self.session.conversation.tool_audit
        self.assertEqual([(a.tool, a.allowed) for a in audit], [("send_payment_link", True)])

    async def test_a_refused_action_reaches_the_model_as_a_result_not_an_error(self) -> None:
        result = await self.run_stream(
            tool_call_event(
                "create_promise_to_pay",
                '{"amount": 5000, "date": "2026-10-01"}',
                finish="tool_calls",
            ),
            completion_event(content="Let me read that back.") + completion_event(finish="stop"),
            gate=self.gate,
        )
        self.assertEqual(result, ["Let me read that back."])
        refusal = json.loads(self.requests[1]["messages"][-1]["content"])
        self.assertFalse(refusal["ok"])
        self.assertIn("cannot record a commitment", refusal["error"])
        self.assertFalse(self.session.conversation.tool_audit[0].allowed)

    async def test_arguments_split_across_chunks_are_reassembled(self) -> None:
        # Split mid-argument so only reassembly can produce a bookable time. The day is
        # computed rather than fixed: the gate rejects a callback already in the past.
        day = clock().today + timedelta(days=3)
        if not is_working_day(day):
            day = next_working_day(day)
        text = day.isoformat() + "T15:00:00"
        await self.run_stream(
            tool_call_event("schedule_callback", '{"when": "' + text[:5])
            + tool_call_event("", text[5:] + '"}', call_id="")
            + completion_event(finish="tool_calls"),
            completion_event(content="Done.") + completion_event(finish="stop"),
            gate=self.gate,
        )
        self.assertTrue(self.session.conversation.tool_audit[0].allowed)
        self.assertIn(day.isoformat(), self.session.conversation.tool_audit[0].detail)

    async def test_text_spoken_before_a_tool_call_is_kept(self) -> None:
        result = await self.run_stream(
            completion_event(content="One moment, ")
            + tool_call_event("check_payment", finish="tool_calls"),
            completion_event(content="no new payment yet.") + completion_event(finish="stop"),
            gate=self.gate,
        )
        self.assertEqual(result, ["One moment, ", "no new payment yet."])
        # The follow-up is told what was already said, so it does not say it again.
        self.assertEqual(self.requests[1]["messages"][-2]["content"], "One moment, ")

    async def test_without_a_gate_a_tool_call_is_still_a_protocol_error(self) -> None:
        with self.assertRaises(ProviderError):
            await self.run_stream(tool_call_event("send_payment_link", finish="tool_calls"))

    async def test_no_gate_means_no_tools_are_offered_at_all(self) -> None:
        await self.run_stream(completion_event(content="hi") + completion_event(finish="stop"))
        self.assertNotIn("tools", self.requests[0])

    async def test_the_tool_round_budget_bounds_the_loop(self) -> None:
        # A model that only ever asks for another action must not loop forever.
        with self.assertRaises(ProviderError):
            await self.run_stream(
                tool_call_event("check_payment", finish="tool_calls"), gate=self.gate
            )
        self.assertLessEqual(len(self.requests), MAX_TOOL_ROUNDS + 1)
