"""Typed values exchanged between calls, providers, and persistence adapters."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import List, Optional, Tuple

from voice_agent.personas.models import (
    Claim,
    ConversationState,
    DecisionAudit,
    PaymentPromise,
    ToolAudit,
)


def utc_now() -> datetime:
    """Return an aware UTC timestamp for persisted lifecycle events."""
    return datetime.now(timezone.utc)


class CallStatus(str, Enum):
    """Terminal call states; transfer requests are distinct from completion."""

    COMPLETED = "completed"
    HANDOFF = "handoff"
    FAILED = "failed"
    CANCELLED = "cancelled"


class Role(str, Enum):
    """Roles understood by every language provider."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True)
class Message:
    """One textual conversation message, independent of provider wire formats."""

    role: Role
    content: str


@dataclass(frozen=True)
class Audio:
    """Mono signed 16-bit little-endian PCM, without a WAV header."""

    pcm: bytes
    sample_rate: int = 16000

    def __post_init__(self) -> None:
        if self.sample_rate not in (8000, 16000, 22050, 24000, 32000, 44100, 48000):
            raise ValueError("Unsupported PCM sample rate")
        if len(self.pcm) % 2:
            raise ValueError("PCM must contain complete 16-bit samples")

    @property
    def duration_seconds(self) -> float:
        """Return the duration computed from sample count and sample rate."""
        return len(self.pcm) / (2 * self.sample_rate)


@dataclass(frozen=True)
class CallerInput:
    """Exactly one completed utterance: text for tests or PCM for voice calls.

    A streaming recognizer supplies text directly and attaches the transcript it
    came from, so the detected language survives without a second ASR request.
    """

    text: Optional[str] = None
    audio: Optional[Audio] = None
    continues: bool = False
    transcript: Optional["Transcript"] = None

    def __post_init__(self) -> None:
        if (self.text is None) == (self.audio is None):
            raise ValueError("Provide exactly one of text or audio")
        if self.transcript is not None and self.audio is not None:
            raise ValueError("A transcript accompanies recognized text, never raw audio")


@dataclass(frozen=True)
class SpeechStarted:
    """Confirmed caller speech onset; cancels only this call's current reply."""


@dataclass(frozen=True)
class PartialTranscript:
    """In-progress recognition, for operator display only.

    Never a completed turn: a streaming recognizer revises these freely, and only a
    final transcript may drive policy, evidence, or a reply.
    """

    text: str


@dataclass(frozen=True)
class Transcript:
    """Final ASR text and provider-detected language, with optional confidence."""

    text: str
    language: Optional[str] = None
    language_confidence: Optional[float] = None


@dataclass(frozen=True)
class CallRequest:
    """Trusted admission context supplied by the future scheduler/router.

    Args:
        call_id: Globally unique attempt ID, stable across delivery retries.
        account_id: Opaque reference to the business record.
        system_prompt: Application-owned instructions, never caller audio.
        language: BCP-47 language used by speech providers.
        opening: Optional initial utterance spoken before receiving input.
        case_id: Business case this attempt belongs to; repeated across retries.
    """

    call_id: str
    account_id: str
    system_prompt: str
    language: str = "en-IN"
    opening: str = ""
    persona: str = "empathetic_collector"
    # A case groups every attempt against one business record. Unlike call_id it is
    # deliberately not unique, so re-running a case never collides with its history.
    case_id: str = ""
    # The demo chooses Tamil explicitly; services remain language-configurable.

    def __post_init__(self) -> None:
        if not self.call_id.strip() or not self.account_id.strip():
            raise ValueError("Call and account IDs must not be empty")
        if len(self.case_id) > 128:
            raise ValueError("Case ID exceeds the configured identifier bound")
        if not self.system_prompt.strip():
            raise ValueError("A trusted system prompt is required")
        if len(self.system_prompt) > 32000 or len(self.opening) > 8000:
            raise ValueError("Prompt or opening exceeds the configured input bound")


@dataclass
class CallSession:
    """Mutable state owned by exactly one call task, never by a provider."""

    request: CallRequest
    started_at: datetime = field(default_factory=utc_now)
    messages: List[Message] = field(default_factory=list)
    language: str = "en-IN"
    language_history: List[str] = field(default_factory=list)
    # Set once the customer has asked for a language in words. After that, automatic
    # detection may not change it: only another explicit request may.
    language_pinned: bool = False
    # True once the caller has established a language of their own. Before that a
    # single clear turn switches; after it, a change needs two consecutive turns, so
    # one code-mixed fragment cannot flip the call.
    language_settled: bool = False
    language_pending: str = ""
    language_pending_turns: int = 0
    conversation: ConversationState = field(default_factory=ConversationState)
    interrupted_turns: int = 0
    pending_transcript: str = ""

    def __post_init__(self) -> None:
        self.language = self.request.language
        self.language_history.append(self.language)
        self.conversation.persona = self.request.persona


@dataclass(frozen=True)
class SessionResult:
    """Orchestrator output; disposition is a label, not a financial side effect."""

    status: CallStatus = CallStatus.COMPLETED
    disposition: str = "conversation_completed"
    summary: str = ""


@dataclass(frozen=True)
class CallOutcome:
    """Immutable terminal record returned to the manager for durable storage."""

    call_id: str
    account_id: str
    status: CallStatus
    disposition: str
    summary: str
    started_at: datetime
    ended_at: datetime
    messages: Tuple[Message, ...]
    error_code: Optional[str] = None
    final_language: str = "en-IN"
    language_history: Tuple[str, ...] = ()
    persona_decisions: Tuple[DecisionAudit, ...] = ()
    interrupted_turns: int = 0
    promise_to_pay: Optional[PaymentPromise] = None
    case_id: str = ""
    tool_calls: Tuple[ToolAudit, ...] = ()
    # The callback booked on this call, in IST, once the customer agreed to it.
    callback_at: Optional[datetime] = None
    # What the customer asserted that only somebody off this call can check: a payment they
    # say they made, cash they say an agent took, a bounce they say was technical, a waiver
    # they asked for. Claims, not findings - the call never decides whether one is true.
    claims: Tuple[Claim, ...] = ()
