"""Sarvam wire formats terminate here; callers see only application values.

The shared SDK client belongs to the worker. Each operation owns its response
stream. No automatic replay: retrying after partial speech could duplicate audio.
"""

import asyncio
import base64
import binascii
import logging
import wave
from contextlib import aclosing, asynccontextmanager
from time import monotonic
from typing import (
    Any,
    AsyncGenerator,
    AsyncIterator,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

import httpx
from pydantic import ValidationError
from sarvamai import AsyncSarvamAI
from sarvamai.core.api_error import ApiError
from sarvamai.speech_to_text_realtime_streaming.socket_client import (
    AsyncSpeechToTextRealtimeStreamingSocketClient,
)
from sarvamai.text_to_speech_streaming.socket_client import (
    AsyncTextToSpeechStreamingSocketClient,
)
from sarvamai.types.audio_output import AudioOutput
from sarvamai.types.chat_completion_chunk import ChatCompletionChunk
from sarvamai.types.configure_connection import ConfigureConnection
from sarvamai.types.configure_connection_data import ConfigureConnectionData
from sarvamai.types.error_response import ErrorResponse
from sarvamai.types.event_response import EventResponse
from sarvamai.types.realtime_audio_input import RealtimeAudioInput
from sarvamai.types.realtime_config_update import RealtimeConfigUpdate
from sarvamai.types.realtime_error import RealtimeError
from sarvamai.types.realtime_session_end import RealtimeSessionEnd
from sarvamai.types.realtime_transcript_final import RealtimeTranscriptFinal
from sarvamai.types.realtime_transcript_partial import RealtimeTranscriptPartial
from sarvamai.types.realtime_vad_speech_start import RealtimeVadSpeechStart
from websockets import WebSocketException

from voice_agent.config import Settings
from voice_agent.personas.actions import MAX_TOOL_CALLS_PER_ROUND
from voice_agent.personas.models import ToolCall
from voice_agent.shared.audio import SILENCE_PEAK, SilenceGate, from_wav, peak_amplitude, to_wav
from voice_agent.shared.errors import ProviderError
from voice_agent.shared.models import (
    Audio,
    CallerInput,
    Message,
    PartialTranscript,
    SpeechStarted,
    Transcript,
)
from voice_agent.shared.ports import ToolGate
from voice_agent.shared.usage import current_usage

_SOCKET_FAILURES = (ApiError, WebSocketException, httpx.HTTPError, ValidationError, OSError)
_LOG = logging.getLogger(__name__)


class SarvamSpeechRecognizer:
    """ASR for VAD-delimited utterances shorter than Sarvam's REST limit."""

    def __init__(
        self, client: AsyncSarvamAI, settings: Settings, capacity: asyncio.Semaphore
    ) -> None:
        """Accept worker-owned SDK client, immutable config, and request slots."""
        self._client = client
        self._settings = settings
        self._capacity = capacity

    async def transcribe(self, audio: Audio, language: str = "unknown") -> Transcript:
        """Accept nonempty PCM under 30 seconds; return Sarvam's final transcript."""
        if not audio.pcm or audio.duration_seconds >= 30:
            raise ValueError("ASR requires a nonempty utterance shorter than 30 seconds")
        usage = current_usage()
        started = monotonic()
        try:
            async with self._capacity:
                result = await self._client.speech_to_text.transcribe(
                    model=self._settings.asr_model,
                    mode="transcribe",
                    language_code=language,
                    file=("utterance.wav", to_wav(audio), "audio/wav"),
                    request_options={"max_retries": 0},
                )
                confidence = result.language_probability
                if confidence is not None and not 0 <= confidence <= 1:
                    raise ProviderError("Sarvam ASR returned invalid language confidence")
                if usage is not None:
                    usage.asr_rest(
                        self._settings.asr_model, audio.duration_seconds, monotonic() - started
                    )
                return Transcript(result.transcript.strip(), result.language_code, confidence)
        except (ApiError, httpx.HTTPError, ValidationError) as exc:
            raise ProviderError("Sarvam ASR failed: " + type(exc).__name__) from None


class SarvamLanguageModel:
    """Asynchronous SSE adapter emitting content deltas only."""

    def __init__(
        self, client: AsyncSarvamAI, settings: Settings, capacity: asyncio.Semaphore
    ) -> None:
        """Accept shared SDK client and the provider concurrency budget."""
        self._client = client
        self._settings = settings
        self._capacity = capacity

    async def stream(
        self, messages: Sequence[Message], gate: Optional[ToolGate] = None
    ) -> AsyncGenerator[str, None]:
        """Yield spoken text, resolving any requested actions through the gate.

        Without a gate the old contract holds exactly: a tool call is a protocol
        error. With one, a `tool_calls` finish is a normal outcome that ends the
        round, runs the requests, and asks the model to continue with the results.
        Any text already streamed in that round has been spoken and is kept.
        """
        payload: List[Dict[str, Any]] = [
            {"role": m.role.value, "content": m.content} for m in messages
        ]
        emitted = False
        while True:
            calls: Dict[int, Dict[str, str]] = {}
            finish: Optional[str] = None
            # What this round has already put in the caller's ear.
            spoken: List[str] = []
            # aclosing propagates barge-in to the round, which owns the SDK stream.
            # Without it a cancelled reply leaves the HTTP response open until GC.
            async with aclosing(self._round(payload, gate)) as rounds:
                async for item in rounds:
                    if isinstance(item, str):
                        emitted = True
                        spoken.append(item)
                        yield item
                    elif isinstance(item, tuple):
                        finish = item[1]
                    else:
                        self._merge_tool_deltas(calls, item)
            if finish != "tool_calls":
                # A completed reply must have said something; a tool round need not.
                if finish != "stop" or not emitted:
                    raise ProviderError("Sarvam returned an incomplete or empty reply")
                return
            if gate is None or not calls or not gate.begin_round():
                raise ProviderError("Sarvam requested an action with no execution budget")
            requested = [
                ToolCall(
                    call.get("id") or "call_" + str(index),
                    call.get("name", ""),
                    call.get("arguments", ""),
                )
                for index, call in sorted(calls.items())
            ][:MAX_TOOL_CALLS_PER_ROUND]
            # The text said before the action goes back with it. Sent as None, the next
            # round never learned it had been spoken: a recorded call apologized for a
            # wrong number, escalated, and then apologized and said goodbye all over again.
            payload.append(
                {
                    "role": "assistant",
                    "content": "".join(spoken) or None,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {"name": call.name, "arguments": call.arguments or "{}"},
                        }
                        for call in requested
                    ],
                }
            )
            for call in requested:
                _LOG.info("Model requested action %s", call.name)
                payload.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": await gate.execute(call),
                    }
                )

    async def _round(
        self, payload: Sequence[Dict[str, Any]], gate: Optional[ToolGate]
    ) -> AsyncGenerator[Union[str, Tuple[str, str], Any], None]:
        """Run one completion; yield text, raw tool-call deltas, and the finish reason."""
        # `tools` is omitted entirely rather than passed as None: the SDK treats an
        # explicit None as a value and sends it.
        optional: Dict[str, Any] = {} if gate is None else {"tools": list(gate.schemas)}
        usage = current_usage()
        # Charged units are the whole payload, so the prompt is measured as sent:
        # the system prompt, the history, and any tool plumbing added this turn.
        prompt_chars = sum(len(str(item.get("content") or "")) for item in payload)
        tool_round = any(item.get("role") == "tool" for item in payload)
        started = monotonic()
        first_delta = 0.0
        completion_chars = 0
        reported: Optional[Any] = None
        try:
            async with self._capacity:
                # The pinned SDK returns an async generator, annotated as an iterator.
                # Close it explicitly on barge-in and consumer early exit.
                stream = cast(
                    AsyncGenerator[ChatCompletionChunk, None],
                    await self._client.chat.completions(
                        model=self._settings.llm_model,
                        messages=cast(Any, payload),
                        stream=True,
                        max_tokens=1024,
                        temperature=0.2,
                        reasoning_effort=None,
                        request_options={"max_retries": 0},
                        **optional,
                    ),
                )
                async with aclosing(stream):
                    async for chunk in stream:
                        if getattr(chunk, "error", None) is not None:
                            raise ProviderError("Sarvam returned a streaming error")
                        # Sent on the final chunk when the account reports it; the SDK
                        # pinned here cannot request it, so absence is normal and the
                        # character counts stand in for it rather than a guess.
                        if getattr(chunk, "usage", None) is not None:
                            reported = chunk.usage
                        for choice in chunk.choices:
                            if choice.delta.tool_calls:
                                if gate is None:
                                    raise ProviderError(
                                        "Tool calls require a separate execution policy"
                                    )
                                for delta in choice.delta.tool_calls:
                                    yield delta
                            if choice.delta.content:
                                if not first_delta:
                                    first_delta = monotonic() - started
                                completion_chars += len(choice.delta.content)
                                yield choice.delta.content
                            if choice.finish_reason:
                                if choice.finish_reason not in ("stop", "tool_calls"):
                                    raise ProviderError("Sarvam did not complete the spoken reply")
                                yield ("finish", choice.finish_reason)
        except (ApiError, httpx.HTTPError, ValueError) as exc:
            raise ProviderError("Sarvam LLM failed: " + type(exc).__name__) from None
        finally:
            # Recorded in `finally` so a cancelled reply still reports what the
            # provider generated before the caller interrupted it.
            if usage is not None:
                usage.llm_request(
                    self._settings.llm_model,
                    prompt_chars,
                    completion_chars,
                    monotonic() - started,
                    first_delta,
                    getattr(reported, "prompt_tokens", None),
                    getattr(reported, "completion_tokens", None),
                    getattr(reported, "total_tokens", None),
                    self._cached_tokens(reported),
                    tool_round=tool_round,
                )

    @staticmethod
    def _cached_tokens(reported: Any) -> Optional[int]:
        """Return prompt tokens the provider billed as cached, when it says so.

        Sarvam charges a reused prefix at a lower rate but documents no parameter to
        request it and no field to read it back, so this reads the OpenAI-shaped
        `prompt_tokens_details.cached_tokens` defensively: an absent or unexpected
        value records nothing rather than a zero that would read as a cache miss.
        """
        details = getattr(reported, "prompt_tokens_details", None)
        if not isinstance(details, dict):
            return None
        value = details.get("cached_tokens")
        return value if isinstance(value, int) and value >= 0 else None

    @staticmethod
    def _merge_tool_deltas(calls: Dict[int, Dict[str, str]], delta: Any) -> None:
        """Accumulate one streamed tool-call fragment; arguments arrive in pieces."""
        entry = calls.setdefault(getattr(delta, "index", 0) or 0, {"arguments": ""})
        if getattr(delta, "id", None):
            entry["id"] = delta.id
        function = getattr(delta, "function", None)
        if function is not None:
            if getattr(function, "name", None):
                entry["name"] = function.name
            if getattr(function, "arguments", None):
                entry["arguments"] += function.arguments


class SarvamSpeechSynthesizer:
    """Sentence synthesis over REST; exposes PCM chunks for any call transport."""

    def __init__(
        self, client: AsyncSarvamAI, settings: Settings, capacity: asyncio.Semaphore
    ) -> None:
        """Accept worker-owned SDK client and synthesis configuration."""
        self._client = client
        self._settings = settings
        self._capacity = capacity

    async def synthesize(self, text: str, language: str) -> AsyncGenerator[Audio, None]:
        """Accept one segment up to 1500 characters; yield validated PCM audio."""
        if not text.strip() or len(text) > 1500:
            raise ValueError("TTS requires between 1 and 1500 text characters")
        usage = current_usage()
        started = monotonic()
        produced = 0.0
        try:
            async with self._capacity:
                result = await self._client.text_to_speech.convert(
                    text=text,
                    language_code=language,
                    model=self._settings.tts_model,
                    speaker=self._settings.speaker,
                    speech_sample_rate=self._settings.output_sample_rate,
                    output_audio_codec="wav",
                    request_options={"max_retries": 0},
                )
            if not result.audios:
                raise ProviderError("Sarvam TTS returned no audio")
            for encoded in result.audios:
                audio = from_wav(base64.b64decode(encoded, validate=True))
                if not audio.pcm or audio.sample_rate != self._settings.output_sample_rate:
                    raise ProviderError("Sarvam TTS returned unexpected audio format")
                produced += audio.duration_seconds
                yield audio
        except (ApiError, httpx.HTTPError, ValueError, binascii.Error, wave.Error, EOFError) as exc:
            raise ProviderError("Sarvam TTS failed: " + type(exc).__name__) from None
        finally:
            # Characters are the billed unit, so they are recorded even when the
            # caller barges in before the audio finishes arriving.
            if usage is not None:
                usage.tts_segment(
                    self._settings.tts_model,
                    len(text),
                    produced,
                    monotonic() - started,
                    streaming=False,
                )


class SarvamTranscriptionStream:
    """One call's realtime ASR socket; Sarvam performs the turn segmentation.

    Local VAD must stay off while this runs: two detectors on one stream
    double-trigger speech onset. The silence gate is not one: it decides only which
    captured packets are worth paying to send, never where a turn ends.
    """

    def __init__(
        self,
        socket: AsyncSpeechToTextRealtimeStreamingSocketClient,
        gate: Optional[SilenceGate] = None,
    ) -> None:
        """Accept a connected socket and the gate owned by exactly this call."""
        self._socket = socket
        self._gate = gate if gate is not None else SilenceGate(hangover_seconds=0)

    async def feed(self, audio: Audio) -> None:
        """Send the part of one captured packet worth transcribing, with backpressure.

        Every packet sent is billed whether or not it carries speech, so the split is
        measured here: it is the only place that sees exactly what went out. A packet
        the gate holds back is billed by nobody and recorded as withheld.
        """
        packets, withheld = self._gate.push(audio)
        usage = current_usage()
        if usage is not None and withheld:
            usage.asr_withheld(withheld)
        for packet in packets:
            if usage is not None:
                usage.asr_packet(
                    packet.duration_seconds, peak_amplitude(packet.pcm) < SILENCE_PEAK
                )
            try:
                await self._socket.send_realtime_audio_input(
                    RealtimeAudioInput(audio=base64.b64encode(packet.pcm).decode("ascii"))
                )
            except _SOCKET_FAILURES as exc:
                raise ProviderError("Sarvam ASR stream failed: " + type(exc).__name__) from None

    async def set_language(self, language: str) -> None:
        """Re-arm detection at the next utterance boundary after an explicit request."""
        try:
            await self._socket.send_realtime_config_update(
                RealtimeConfigUpdate(language_code=language)
            )
        except _SOCKET_FAILURES as exc:
            raise ProviderError("Sarvam ASR stream failed: " + type(exc).__name__) from None

    async def events(
        self,
    ) -> AsyncGenerator[Union[SpeechStarted, PartialTranscript, CallerInput], None]:
        """Yield onset, revisable partials, and final utterances.

        Only a final transcript is a completed caller turn; partials exist so an
        operator can watch recognition arrive.
        """
        try:
            async for message in self._socket:
                if isinstance(message, RealtimeError):
                    # A non-fatal error leaves the socket usable; only fatal ones end
                    # the call. Codes are logged without the provider's message text.
                    if not message.is_fatal:
                        _LOG.warning("Sarvam ASR stream reported %s", message.code)
                        continue
                    raise ProviderError("Sarvam ASR stream returned a fatal error")
                if isinstance(message, RealtimeSessionEnd):
                    return
                if isinstance(message, RealtimeVadSpeechStart):
                    yield SpeechStarted()
                elif isinstance(message, RealtimeTranscriptPartial) and message.text.strip():
                    yield PartialTranscript(message.text.strip())
                elif isinstance(message, RealtimeTranscriptFinal) and message.text.strip():
                    text = message.text.strip()
                    yield CallerInput(
                        text=text,
                        transcript=Transcript(text, message.language, message.language_confidence),
                    )
        except _SOCKET_FAILURES as exc:
            raise ProviderError("Sarvam ASR stream failed: " + type(exc).__name__) from None


class SarvamStreamingRecognizer:
    """Open one realtime recognition socket per call, with automatic language detection."""

    def __init__(self, client: AsyncSarvamAI, settings: Settings) -> None:
        """Accept the worker-owned SDK client and immutable stream configuration."""
        self._client = client
        self._settings = settings

    @asynccontextmanager
    async def open(self) -> AsyncIterator[SarvamTranscriptionStream]:
        """Connect with server-side VAD; close the socket on exit or cancellation."""
        settings = self._settings
        usage = current_usage()
        started = monotonic()
        try:
            # Every numeric query parameter on this endpoint is sent as a string.
            async with self._client.speech_to_text_realtime_streaming.connect(
                language_code="auto",
                model=settings.asr_realtime_model,
                stream_type="fast",
                mode=settings.asr_mode,
                endpointing="vad",
                encoding="linear16",
                sample_rate=str(settings.input_sample_rate),
                silence_duration_ms=str(settings.asr_silence_ms),
            ) as socket:
                # One gate per socket: its open/closed state is this call's.
                yield SarvamTranscriptionStream(
                    socket,
                    SilenceGate(
                        settings.asr_gate_hangover_ms / 1000,
                        settings.asr_gate_pre_roll_ms / 1000,
                    ),
                )
        except _SOCKET_FAILURES as exc:
            raise ProviderError("Sarvam ASR stream failed: " + type(exc).__name__) from None
        finally:
            if usage is not None:
                usage.asr_socket(settings.asr_realtime_model, monotonic() - started)


class SarvamSynthesisStream:
    """One reply's TTS socket; segments are synthesized in order on one connection."""

    def __init__(
        self, socket: AsyncTextToSpeechStreamingSocketClient, sample_rate: int, model: str = ""
    ) -> None:
        """Accept a configured socket, its sample rate, and the model it was opened on."""
        self._socket = socket
        self._sample_rate = sample_rate
        self._model = model

    def _decode(self, message: AudioOutput) -> Audio:
        payload = base64.b64decode(message.data.audio, validate=True)
        if not payload:
            raise ProviderError("Sarvam TTS stream returned an empty audio chunk")
        # Only the first chunk of a segment carries a container header.
        if payload[:4] == b"RIFF":
            audio = from_wav(payload)
        elif "wav" in message.data.content_type or "linear16" in message.data.content_type:
            audio = Audio(payload, self._sample_rate)
        else:
            raise ProviderError(
                "Sarvam TTS stream returned unsupported audio: " + message.data.content_type
            )
        if audio.sample_rate != self._sample_rate:
            raise ProviderError("Sarvam TTS stream returned an unexpected sample rate")
        return audio

    async def speak(self, text: str) -> AsyncGenerator[Audio, None]:
        """Accept one segment up to 2500 characters; yield its PCM as it is generated."""
        if not text.strip() or len(text) > 2500:
            raise ValueError("TTS requires between 1 and 2500 text characters")
        usage = current_usage()
        started = monotonic()
        produced = 0.0
        try:
            await self._socket.convert(text)
            await self._socket.flush()
            async for message in self._socket:
                if isinstance(message, ErrorResponse):
                    raise ProviderError("Sarvam TTS stream returned an error")
                if isinstance(message, AudioOutput):
                    audio = self._decode(message)
                    produced += audio.duration_seconds
                    yield audio
                elif isinstance(message, EventResponse):
                    return
        except (*_SOCKET_FAILURES, binascii.Error, wave.Error, EOFError, ValueError) as exc:
            raise ProviderError("Sarvam TTS stream failed: " + type(exc).__name__) from None
        finally:
            if usage is not None:
                usage.tts_segment(
                    self._model, len(text), produced, monotonic() - started, streaming=True
                )


class SarvamStreamingSynthesizer:
    """Open one synthesis socket per assistant reply, at that reply's language."""

    def __init__(self, client: AsyncSarvamAI, settings: Settings) -> None:
        """Accept the worker-owned SDK client and immutable synthesis configuration."""
        self._client = client
        self._settings = settings

    @asynccontextmanager
    async def open(self, language: str) -> AsyncIterator[SarvamSynthesisStream]:
        """Connect and configure once; close the socket on exit or barge-in."""
        settings = self._settings
        usage = current_usage()
        started = monotonic()
        try:
            async with self._client.text_to_speech_streaming.connect(
                model=settings.tts_model, send_completion_event=True
            ) as socket:
                # The SDK's configure() helper omits `temperature` in 0.1.32, though
                # bulbul:v3 and the wire model both support it, so the typed config
                # message is built here instead. Still an SDK model, not a raw request.
                await socket._send_model(
                    ConfigureConnection(
                        data=ConfigureConnectionData(
                            language_code=language,
                            speaker=settings.speaker,
                            speech_sample_rate=settings.output_sample_rate,
                            # Normalizes numbers and English words inside Tamil sentences.
                            enable_preprocessing=True,
                            output_audio_codec=settings.tts_codec,
                            min_buffer_size=settings.tts_min_buffer_size,
                            max_chunk_length=settings.tts_max_chunk_length,
                            pace=settings.tts_pace,
                            temperature=settings.tts_temperature,
                        )
                    )
                )
                yield SarvamSynthesisStream(socket, settings.output_sample_rate, settings.tts_model)
        except _SOCKET_FAILURES as exc:
            raise ProviderError("Sarvam TTS stream failed: " + type(exc).__name__) from None
        finally:
            if usage is not None:
                usage.tts_socket(settings.tts_model, language, monotonic() - started)
