"""Application boundaries. Dependencies are objects, not runtime callbacks."""

from typing import (
    Any,
    AsyncContextManager,
    AsyncGenerator,
    AsyncIterator,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Union,
)

from voice_agent.personas.models import ToolCall
from voice_agent.shared.models import (
    Audio,
    CallerInput,
    CallOutcome,
    CallSession,
    Message,
    PartialTranscript,
    SessionResult,
    SpeechStarted,
    Transcript,
)


class SpeechRecognizer(Protocol):
    """Translate a completed PCM utterance into plain text."""

    async def transcribe(self, audio: Audio, language: str = "unknown") -> Transcript:
        """Accept PCM; return final text and detected language (unknown enables detection)."""
        ...


class TranscriptionStream(Protocol):
    """One call's live recognition channel; the provider owns turn segmentation.

    Local VAD must not run alongside a provider that performs its own endpointing.
    """

    async def feed(self, audio: Audio) -> None:
        """Send captured PCM; apply backpressure rather than dropping audio."""
        ...

    async def set_language(self, language: str) -> None:
        """Re-arm detection after the caller explicitly requests another language."""
        ...

    def events(self) -> AsyncIterator[Union[SpeechStarted, PartialTranscript, CallerInput]]:
        """Yield onset, in-progress text, and completed utterances until close.

        A consumer must treat PartialTranscript as display only and never as a turn.
        """
        ...


class StreamingSpeechRecognizer(Protocol):
    """Open one recognition channel per call; never shared between calls."""

    def open(self) -> AsyncContextManager[TranscriptionStream]:
        """Return a channel that closes its provider connection on exit."""
        ...


class SynthesisStream(Protocol):
    """One reply's synthesis channel, reused across that reply's segments."""

    def speak(self, text: str) -> AsyncGenerator[Audio, None]:
        """Accept one bounded segment; yield its ordered PCM as it is generated."""
        ...


class StreamingSpeechSynthesizer(Protocol):
    """Open one synthesis channel per assistant reply, at the reply's language."""

    def open(self, language: str) -> AsyncContextManager[SynthesisStream]:
        """Return a channel that closes its provider connection on exit."""
        ...


class ToolGate(Protocol):
    """Decide and perform the actions a model requests, for exactly one call.

    The provider adapter never executes anything itself: it hands each requested
    call here and forwards whatever string comes back. A refusal is an ordinary
    result, so a denied action still produces a spoken reply.
    """

    @property
    def schemas(self) -> Sequence[Mapping[str, Any]]:
        """Return the function schemas offered to the model on this call."""
        ...

    def begin_round(self) -> bool:
        """Consume one tool round; return False once the turn's budget is spent."""
        ...

    async def execute(self, call: ToolCall) -> str:
        """Resolve one requested action; return the result the model reads back."""
        ...


class LanguageModel(Protocol):
    """Generate spoken reply text without exposing provider event objects."""

    def stream(
        self, messages: Sequence[Message], gate: Optional[ToolGate] = None
    ) -> AsyncGenerator[str, None]:
        """Accept ordered history; yield only new reply text, never reasoning.

        With a gate, the model may request actions: the adapter resolves them through
        the gate and continues the same reply. Tool plumbing never enters the history
        the caller supplied, so the recorded transcript stays speakable text only.
        """
        ...


class SpeechSynthesizer(Protocol):
    """Synthesize a bounded text segment into one or more PCM chunks."""

    def synthesize(self, text: str, language: str) -> AsyncGenerator[Audio, None]:
        """Accept spoken text and language; yield ordered mono PCM audio."""
        ...


class CallTransport(Protocol):
    """Exotel integration boundary; implementation owns framing and playback.

    Receive must deliver bounded, completed utterances. Send methods apply
    backpressure. Close must be idempotent. No model or database dependencies.
    """

    @property
    def wants_audio(self) -> bool:
        """Return whether the transport requires synthesis in addition to text."""
        ...

    async def receive(self) -> Optional[Union[CallerInput, SpeechStarted, PartialTranscript]]:
        """Return onset/final audio events, or None to drain and end input.

        A live disconnect must cancel the owning call task or raise an error.
        Long utterance chunks set continues=True until the final chunk. A
        PartialTranscript only says the caller is still speaking, so the silence
        check-ins wait; it is never a turn and never cancels a reply.
        """
        ...

    async def send_text(self, text: str) -> None:
        """Deliver one complete assistant segment to the transcript sink."""
        ...

    async def send_audio(self, audio: Audio) -> None:
        """Deliver PCM with backpressure; return when accepted for playback.

        Returning means queued, not heard. Consecutive chunks of one segment must
        play back-to-back without a gap, so do not drain here.
        """
        ...

    async def drain(self) -> None:
        """Return once queued playback has actually been heard.

        Called at a segment boundary before the segment is recorded as spoken, so a
        cancelled segment never enters the transcript.
        """
        ...

    async def interrupt(self) -> None:
        """Immediately clear queued playback; old output must not resume afterward."""
        ...

    async def set_thinking(self, active: bool) -> bool:
        """Start or stop the sound of the agent working - typing - under any pause.

        Never heard over the agent's own speech, and stopped by `interrupt`. Returns
        whether a sound is actually playing, so a caller can skip a pause that would
        otherwise be silence; a transport with no such sound returns False.
        """
        ...

    async def close(self) -> None:
        """Release session transport resources; safe to repeat."""
        ...


class SessionStore(Protocol):
    """Temporary snapshots with expiry; never the durable source of truth."""

    async def put(self, call_id: str, payload: str, ttl_seconds: int) -> None:
        """Store a serialized snapshot with a finite TTL."""
        ...

    async def delete(self, call_id: str) -> None:
        """Remove a snapshot after its outcome has been committed."""
        ...


class OutcomeRepository(Protocol):
    """Durable call admission and terminal outcomes, keyed by attempt ID."""

    async def begin(self, session: CallSession) -> bool:
        """Atomically insert admission; return False if this ID already exists."""
        ...

    async def finish(self, outcome: CallOutcome) -> None:
        """Commit an outcome idempotently; reject conflicting terminal writes."""
        ...

    async def get(self, call_id: str) -> Optional[CallOutcome]:
        """Read a committed outcome, or None for an absent/unfinished attempt."""
        ...


class HumanCallGateway(Protocol):
    """Future human desk adapter, separate from the AI provider stack."""

    async def handle(self, session: CallSession, transport: CallTransport) -> SessionResult:
        """Await actual human handling and return the recorded disposition."""
        ...
