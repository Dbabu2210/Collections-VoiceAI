"""Worker-shared orchestration with independently interruptible call tasks."""

import asyncio
import logging
from contextlib import aclosing, asynccontextmanager
from time import monotonic
from typing import Any, AsyncIterator, Mapping, Optional, Sequence, Set, Union

from voice_agent.config import Settings
from voice_agent.personas.models import Guidance, ToolCall
from voice_agent.personas.service import PersonaService
from voice_agent.personas.spoken import NO_ANSWER_CLOSE, check_in_line
from voice_agent.providers.factory import Providers
from voice_agent.shared.diagnostics import OperationLog
from voice_agent.shared.language import apply_transcript_language
from voice_agent.shared.models import (
    CallerInput,
    CallSession,
    CallStatus,
    Message,
    PartialTranscript,
    Role,
    SessionResult,
    SpeechStarted,
)
from voice_agent.shared.ports import CallTransport, SynthesisStream, ToolGate
from voice_agent.shared.pronunciation import for_speech
from voice_agent.shared.streaming import SentenceBuffer, segmenter
from voice_agent.shared.usage import current_usage

InputEvent = Optional[Union[CallerInput, SpeechStarted, PartialTranscript]]
_LOG = logging.getLogger(__name__)


class _Typing:
    """The typing sound under one reply: after a delay, and while an action runs.

    A person working out an answer or looking something up is heard doing it; a model
    doing the same is otherwise heard as dead air. The reasons overlap - a slow reply
    that also runs an action - so the sound stays on while any of them holds.
    """

    def __init__(self, transport: CallTransport) -> None:
        """Accept the transport whose pauses the sound is played under."""
        self._transport = transport
        self._holds = 0
        self._cue: Optional[asyncio.Task[None]] = None
        self._cue_held = False

    def cue(self, delay: float) -> None:
        """Start the sound after `delay` seconds, unless the voice has started by then.

        A reply that begins quickly never hears it, so a fast answer does not blip.
        """
        self._cue = asyncio.create_task(self._after(delay))

    async def _after(self, delay: float) -> None:
        await asyncio.sleep(delay)
        self._cue_held = True
        await self.hold()

    async def hold(self) -> None:
        """Keep the sound on until the matching `release`."""
        self._holds += 1
        if self._holds == 1:
            await self._transport.set_thinking(True)

    async def release(self) -> None:
        """End one reason for the sound; it stops once none is left."""
        self._holds = max(self._holds - 1, 0)
        if not self._holds:
            await self._transport.set_thinking(False)

    async def speaking(self) -> None:
        """The voice has started, so the wait the delayed cue was covering is over."""
        if self._cue is not None and not self._cue.done():
            self._cue.cancel()
            await asyncio.gather(self._cue, return_exceptions=True)
        self._cue = None
        if self._cue_held:
            self._cue_held = False
            await self.release()

    async def close(self) -> None:
        """End every reason at once: the reply finished, failed, or was talked over."""
        await self.speaking()
        if self._holds:
            self._holds = 0
            await self._transport.set_thinking(False)


class _CuedGate:
    """Hold the typing sound for as long as a requested action takes to run."""

    def __init__(self, gate: ToolGate, typing: _Typing) -> None:
        """Wrap one call's gate; every decision stays the gate's own."""
        self._gate = gate
        self._typing = typing

    @property
    def schemas(self) -> Sequence[Mapping[str, Any]]:
        """Return the wrapped gate's function schemas."""
        return self._gate.schemas

    def begin_round(self) -> bool:
        """Consume one of the wrapped gate's tool rounds."""
        return self._gate.begin_round()

    async def execute(self, call: ToolCall) -> str:
        """Run the action through the gate, with the typing sound under the wait."""
        await self._typing.hold()
        try:
            return await self._gate.execute(call)
        finally:
            await self._typing.release()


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
        typing: Optional[_Typing] = None,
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
                        if typing is not None:
                            # The typing covers the wait for the voice, never the voice.
                            await typing.speaking()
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
        # The typing sound covers a reply that is slow to start, and any action it runs.
        typing = _Typing(transport)
        gate: Optional[ToolGate] = (
            _CuedGate(self._personas.actions(session), typing)
            if self._personas is not None
            else None
        )
        # The model is asked while the voice socket opens, not after it. Opening the
        # socket took about 0.8 s on a live call, and every model turn waited that long
        # before its request was even sent. The text waits in the queue until it is ready.
        deltas: asyncio.Queue[Optional[str]] = asyncio.Queue()
        producer = asyncio.create_task(self._produce(session, guidance, gate, deltas))
        typing.cue(self._settings.thinking_sound_delay_seconds)
        try:
            async with self._synthesis(session, transport) as speech:
                while (delta := await deltas.get()) is not None:
                    count += len(delta)
                    for text in sentences.push(delta):
                        await self._deliver(text, session, transport, speech, typing)
                # A failed stream ends with the same sentinel; awaiting it raises the error.
                await producer
                tail = sentences.flush()
                if tail:
                    await self._deliver(tail, session, transport, speech, typing)
        finally:
            # Barge-in lands here too, and the model's stream is closed, never left open.
            producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)
            await typing.close()
        if not count:
            raise ValueError("Language provider returned an empty reply")

    async def _produce(
        self,
        session: CallSession,
        guidance: Guidance,
        gate: Optional[ToolGate],
        deltas: asyncio.Queue[Optional[str]],
    ) -> None:
        """Stream the model's reply into the queue, always ending it with a sentinel.

        The reply bound is enforced here rather than by the reader, so text can never
        pile up in the queue past it while the socket is still opening.
        """
        count = 0
        try:
            async with aclosing(
                self._providers.llm.stream(self._history(session, guidance), gate)
            ) as stream:
                async for delta in stream:
                    count += len(delta)
                    if count > self._settings.max_reply_chars:
                        raise ValueError("Reply exceeded configured character bound")
                    deltas.put_nowait(delta)
        finally:
            deltas.put_nowait(None)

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

    async def _note_down(self, transport: CallTransport) -> None:
        """Let the caller hear the note being typed, when there is a sound to hear.

        With no sound the pause is skipped: silence between two lines is dead air, not
        somebody writing.
        """
        try:
            if await transport.set_thinking(True):
                await asyncio.sleep(self._settings.note_typing_seconds)
        finally:
            await transport.set_thinking(False)

    async def _check_in(self, session: CallSession, transport: CallTransport, attempt: int) -> bool:
        """Ask whether a silent caller is still there, or close once they never answered.

        `attempt` counts the check-ins already made since the caller last spoke. Returns
        True for the close, which ends the call. Spoken verbatim, like the opening:
        there is nothing for a model to decide, and a model round trip would be another
        second of the silence being asked about.
        """
        started = monotonic()
        usage = current_usage()
        closing = attempt >= self._settings.idle_prompt_limit
        try:
            async with asyncio.timeout(self._settings.turn_timeout_seconds):
                if closing:
                    line = NO_ANSWER_CLOSE.get(session.language) or NO_ANSWER_CLOSE["en-IN"]
                else:
                    line = check_in_line(attempt, session.language)
                    # Set before it is spoken, so an "ஆமா" said over it still answers
                    # the check-in rather than whatever was asked before the silence.
                    session.conversation.presence_check = True
                async with self._synthesis(session, transport) as speech:
                    await self._deliver(line, session, transport, speech)
            if closing:
                session.conversation.disposition = "no_answer"
            return closing
        finally:
            if usage is not None:
                usage.turn(
                    "idle_prompt",
                    monotonic() - started,
                    language=session.language,
                    closing=closing,
                )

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
                    if guidance.then_note:
                        # "I'll note that down", the sound of it being noted, then the close.
                        await self._note_down(transport)
                        await self._deliver(guidance.then_note, session, transport, speech)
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
        # The silence the check-ins listen for: nothing from the caller and nothing
        # playing since `quiet_since`. Every partial transcript moves it, so a caller
        # still talking is never asked whether they are there. A speech onset with no
        # words holds them off only for a few windows, since that onset was noise.
        idle = self._settings.idle_prompt_seconds
        quiet_since = monotonic()
        caller_speaking = False
        check_ins = 0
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
                timeout: Optional[float] = None
                if (
                    idle
                    and reply is None
                    and pending is None
                    and receiver is not None
                    and not session.pending_transcript
                ):
                    window = idle * 3 if caller_speaking else idle
                    timeout = max(quiet_since + window - monotonic(), 0.0)
                done, _ = await asyncio.wait(
                    waiting, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
                )
                if not done:
                    # Silence for the whole window: ask whether they are still there, or
                    # close the call once the check-ins have gone unanswered.
                    caller_speaking = False
                    reply = asyncio.create_task(self._check_in(session, transport, check_ins))
                    check_ins += 1
                    continue
                if receiver is not None and receiver in done:
                    incoming = receiver.result()
                    receiver = None
                    quiet_since = monotonic()
                    if incoming is None:
                        exhausted = True
                    elif isinstance(incoming, SpeechStarted):
                        caller_speaking = True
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
                    elif isinstance(incoming, PartialTranscript):
                        # Words still arriving: the caller is mid-sentence, so the
                        # silence a check-in waits for has not begun. Moving
                        # `quiet_since` above is all it does; it is never a turn.
                        pass
                    else:
                        caller_speaking = False
                        check_ins = 0
                        pending = incoming
                if reply is not None and reply in done:
                    terminal = reply.result()
                    reply = None
                    quiet_since = monotonic()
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
                    # Cash the bank never saw needs a person to check it against the agent,
                    # and a fraud check that closed as COMPLETED is a fraud check nobody runs.
                    "field_collection_reconciliation",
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
