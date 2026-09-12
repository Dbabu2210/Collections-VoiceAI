"""Worker-shared orchestration with independently interruptible call tasks."""

import asyncio
import logging
from contextlib import aclosing, asynccontextmanager
from time import monotonic
from typing import AsyncIterator, Optional, Sequence, Set, Union

from voice_agent.config import Settings
from voice_agent.personas.models import Guidance
from voice_agent.personas.service import PersonaService
from voice_agent.providers.factory import Providers
from voice_agent.shared.diagnostics import OperationLog
from voice_agent.shared.language import apply_transcript_language
from voice_agent.shared.models import (
    CallerInput,
    CallSession,
    CallStatus,
    Message,
    Role,
    SessionResult,
    SpeechStarted,
)
from voice_agent.shared.ports import CallTransport, SynthesisStream
from voice_agent.shared.pronunciation import for_speech
from voice_agent.shared.streaming import SentenceBuffer, segmenter
from voice_agent.shared.usage import current_usage

InputEvent = Optional[Union[CallerInput, SpeechStarted]]
_LOG = logging.getLogger(__name__)


class Orchestrator:
    """Share providers, never conversation state or cancellation flags.

    Each run owns one input task and at most one ASR/policy/reply task. Speech onset
    cancels that call's active generation and clears transport playback immediately.
    Input capture/VAD continues while models and playback are awaited.
    """

    def __init__(
        self, providers: Providers, settings: Settings, personas: Optional[PersonaService] = None
    ) -> None:
        """Accept shared providers, resource bounds, and optional domain policy."""
        self._providers = providers
        self._settings = settings
        self._personas = personas

    def _history(self, session: CallSession, guidance: Guidance) -> Sequence[Message]:
        """Order the request so the reusable prefix is as long as this turn allows.

        The provider bills a prefix it has already seen at a lower rate, and a prefix
        only counts up to the first token that differs. Putting the per-turn block
        last leaves the static prompt and the whole conversation so far identical to
        the previous request, so the cache covers a prefix that grows with the call
        instead of stopping at the system prompt. It is also where the per-turn
        language directive was already going, for the unrelated reason that a model
        loses the instruction buried in a long prompt.

        Set TURN_PROMPT_POSITION=leading to fold the block back into the system
        message exactly as before, should a trailing system message ever confuse the
        model. That costs the cache, not correctness.
        """
        history = session.messages[-self._settings.max_history_messages :]
        while history and history[0].role is Role.ASSISTANT:
            history = history[1:]
        prompt = session.request.system_prompt + "\n\n" + guidance.prompt
        if not guidance.turn:
            return [Message(Role.SYSTEM, prompt), *history]
        if self._settings.turn_prompt_position == "leading":
            return [Message(Role.SYSTEM, prompt + guidance.turn), *history]
        return [Message(Role.SYSTEM, prompt), *history, Message(Role.SYSTEM, guidance.turn)]

    @asynccontextmanager
    async def _synthesis(
        self, session: CallSession, transport: CallTransport
    ) -> AsyncIterator[Optional[SynthesisStream]]:
        """Hold one synthesis socket for a whole reply, or None on the REST path.

        The socket is opened at the reply's language and closed on completion or
        barge-in, so a language change between turns always reconfigures the voice.
        """
        if transport.wants_audio and self._providers.streaming_tts is not None:
            async with self._providers.streaming_tts.open(session.language) as speech:
                yield speech
        else:
            yield None

    async def _deliver(
        self,
        text: str,
        session: CallSession,
        transport: CallTransport,
        speech: Optional[SynthesisStream] = None,
    ) -> None:
        # Fixed before synthesis, and kept for the transcript and the model's own
        # history: what was heard is the record, and the next turn should reuse the
        # word that was actually pronounceable.
        text = for_speech(text, session.language)
        if transport.wants_audio:
            audio_stream = (
                speech.speak(text)
                if speech is not None
                else self._providers.tts.synthesize(text, session.language)
            )
            with OperationLog(session.request.call_id, "speech delivery"):
                async with aclosing(audio_stream) as stream:
                    _LOG.info("Call %s: waiting for TTS audio", session.request.call_id)
                    async for audio in stream:
                        _LOG.info(
                            "Call %s: TTS audio ready (%.2fs, %s Hz)",
                            session.request.call_id,
                            audio.duration_seconds,
                            audio.sample_rate,
                        )
                        await transport.send_audio(audio)
                # Queued chunks play gaplessly and the first one is already audible;
                # this waits for the tail so the segment is recorded once it was heard.
                with OperationLog(session.request.call_id, "playback of queued audio"):
                    await transport.drain()
        session.messages.append(Message(Role.ASSISTANT, text))
        await transport.send_text(text)

    async def _reply(
        self, session: CallSession, transport: CallTransport, guidance: Guidance
    ) -> None:
        # A segment is a breath, not a sentence: see SentenceBuffer for why splitting
        # a two-sentence reply in half is audible, and TamilSentenceBuffer for why a
        # Tamil reply cannot be broken at the same marks an English one is.
        sentences = segmenter(session.language, self._settings.tts_segment_min_chars)
        count = 0
        # Actions are offered only while a policy is present to gate them. Without a
        # persona service there is nothing to decide what the model may actually do.
        gate = self._personas.actions(session) if self._personas is not None else None
        async with self._synthesis(session, transport) as speech:
            async with aclosing(
                self._providers.llm.stream(self._history(session, guidance), gate)
            ) as stream:
                async for delta in stream:
                    count += len(delta)
                    if count > self._settings.max_reply_chars:
                        raise ValueError("Reply exceeded configured character bound")
                    for text in sentences.push(delta):
                        await self._deliver(text, session, transport, speech)
                tail = sentences.flush()
                if tail:
                    await self._deliver(tail, session, transport, speech)
        if not count:
            raise ValueError("Language provider returned an empty reply")

    async def _opening(self, session: CallSession, transport: CallTransport) -> bool:
        started = monotonic()
        usage = current_usage()
        try:
            return await self._speak_opening(session, transport)
        finally:
            if usage is not None:
                usage.turn("opening", monotonic() - started, language=session.language)

    async def _speak_opening(self, session: CallSession, transport: CallTransport) -> bool:
        async with asyncio.timeout(self._settings.turn_timeout_seconds):
            # The opening is known in full, so splitting it wins nothing and costs a
            # synthesis round trip mid-greeting - which is exactly what a recorded
            # greeting sounded like: a name, a gap, an account, a gap, a question.
            # Only the REST bound still applies.
            buffer = SentenceBuffer(1500, min_chars=1500)
            segments = buffer.push(session.request.opening)
            tail = buffer.flush()
            if tail:
                segments.append(tail)
            async with self._synthesis(session, transport) as speech:
                for segment in segments:
                    await self._deliver(segment, session, transport, speech)
        return False

    async def _turn(
        self, incoming: CallerInput, session: CallSession, transport: CallTransport
    ) -> bool:
        """Handle one caller utterance, recording what the turn cost in wall clock."""
        started = monotonic()
        usage = current_usage()
        try:
            return await self._handle(incoming, session, transport)
        finally:
            # A cancelled turn is still a turn that was paid for, so it is timed in
            # `finally` and labelled by how it ended.
            if usage is not None:
                usage.turn(
                    "caller",
                    monotonic() - started,
                    language=session.language,
                    persona=session.conversation.persona,
                    disposition=session.conversation.disposition or None,
                    continues=incoming.continues or None,
                )

    async def _handle(
        self, incoming: CallerInput, session: CallSession, transport: CallTransport
    ) -> bool:
        async with asyncio.timeout(self._settings.turn_timeout_seconds):
            text = incoming.text or ""
            if incoming.audio is not None:
                with OperationLog(session.request.call_id, "transcription"):
                    transcript = await self._providers.asr.transcribe(incoming.audio, "unknown")
                apply_transcript_language(session, transcript)
                text = transcript.text
            elif incoming.transcript is not None:
                apply_transcript_language(session, incoming.transcript)
            combined = " ".join(part for part in (session.pending_transcript, text.strip()) if part)
            if len(combined) > 8000:
                raise ValueError("Caller utterance exceeded configured bound")
            if incoming.continues:
                session.pending_transcript = combined
                return False
            session.pending_transcript = ""
            if not combined:
                return False
            session.messages.append(Message(Role.USER, combined))
            # Handling policy is local and synchronous by default; see
            # personas/assessment.py:LocalTurnAnalyzer for why there is no model call.
            guidance = await self._personas.guide(session) if self._personas else Guidance("")
            _LOG.info(
                "Call %s: language=%s persona=%s current_disposition=%s (call still active)",
                session.request.call_id,
                session.language,
                session.conversation.persona,
                session.conversation.disposition,
            )
            if guidance.spoken_override:
                async with self._synthesis(session, transport) as speech:
                    await self._deliver(guidance.spoken_override, session, transport, speech)
            else:
                with OperationLog(session.request.call_id, "reply generation and delivery"):
                    await self._reply(session, transport, guidance)
            if guidance.requests_promise_confirmation:
                session.conversation.promise_read_back = True
            return guidance.terminal

    async def run(self, session: CallSession, transport: CallTransport) -> SessionResult:
        """Run a duplex session and return its disposition after input/output drain.

        SpeechStarted cancels only this session's active turn. None is orderly
        input exhaustion (scripted files); a live transport raises on disconnect.
        Every spawned task is awaited before returning or propagating failure.
        """
        reply: Optional[asyncio.Task[bool]] = None
        receiver: Optional[asyncio.Task[InputEvent]] = None
        pending: Optional[CallerInput] = None
        exhausted = False
        turns = 0
        if session.request.opening:
            reply = asyncio.create_task(self._opening(session, transport))
        try:
            while True:
                if reply is None and pending is not None:
                    if turns >= self._settings.max_turns:
                        session.conversation.disposition = "turn_limit_reached"
                        break
                    reply = asyncio.create_task(self._turn(pending, session, transport))
                    if not pending.continues:
                        turns += 1
                    pending = None
                if not exhausted and receiver is None and pending is None:
                    receiver = asyncio.create_task(transport.receive())
                waiting: Set[asyncio.Task[object]] = set()
                if receiver is not None:
                    waiting.add(receiver)
                if reply is not None:
                    waiting.add(reply)
                if not waiting:
                    break
                done, _ = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                if receiver is not None and receiver in done:
                    incoming = receiver.result()
                    receiver = None
                    if incoming is None:
                        exhausted = True
                    elif isinstance(incoming, SpeechStarted):
                        if reply is not None and not reply.done():
                            _LOG.info(
                                "Call %s: VAD detected speech; cancelling active response "
                                "and clearing playback",
                                session.request.call_id,
                            )
                            reply.cancel()
                            usage = current_usage()
                            if usage is not None:
                                usage.record("turn.interrupted")
                            await transport.interrupt()
                            await asyncio.gather(reply, return_exceptions=True)
                            reply = None
                            session.interrupted_turns += 1
                    else:
                        pending = incoming
                if reply is not None and reply in done:
                    terminal = reply.result()
                    reply = None
                    if terminal:
                        break
            state = session.conversation
            status = (
                CallStatus.HANDOFF
                if state.crisis_active
                or state.disposition
                in {
                    "specialist_review_required",
                    "account_verification_required",
                }
                else CallStatus.COMPLETED
            )
            return SessionResult(
                status,
                state.disposition,
                "Call ended after {} caller utterances; final handling: {}.".format(
                    turns, state.persona
                ),
            )
        finally:
            tasks = [task for task in (receiver, reply) if task is not None]
            for task in tasks:
                if not task.done():
                    task.cancel()
            try:
                await transport.interrupt()
            finally:
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
