"""Environment configuration read once at the application composition root."""

import os
from dataclasses import dataclass, field

from voice_agent.personas.spoken import AGENT_NAME


@dataclass(frozen=True)
class Settings:
    """Worker limits and provider settings; secrets are excluded from repr."""

    sarvam_api_key: str = field(default="", repr=False)
    asr_provider: str = "sarvam"
    llm_provider: str = "sarvam"
    tts_provider: str = "sarvam"
    asr_model: str = "saaras:v3"
    llm_model: str = "sarvam-105b-conversations"
    tts_model: str = "bulbul:v3"
    # The voice the agent is heard in. It has to match the name spoken in the
    # greeting: a default of "Rohan" here and "priya" from the environment once meant
    # the same agent introduced itself by one name in two different voices, depending
    # on how Settings was built. "Rohan" is a male bulbul:v3 voice and goes with
    # AGENT_NAME "Rohan"; change the two together. Sarvam speaker names are lowercase.
    speaker: str = "Rohan"
    # Spoken in the greeting, on behalf of the bank named in the account evidence.
    # TRAI requires the caller to identify themselves, so this is never empty. The
    # spelling lives in personas/spoken.py, which is where the greeting is written.
    agent_name: str = AGENT_NAME
    output_sample_rate: int = 16000
    # "realtime" uses Sarvam's WebSocket endpoints; "rest" keeps the request/response
    # path with local Silero VAD. Never run both VAD implementations on one stream.
    asr_transport: str = "realtime"
    tts_transport: str = "realtime"
    asr_realtime_model: str = "saaras:v3-realtime"
    # "trailing" puts the per-turn instructions after the history, which keeps the
    # static prompt and the conversation so far byte-identical between turns and so
    # eligible for the provider's cached-input rate. "leading" folds them back into
    # the system message, the shape used before caching was considered.
    turn_prompt_position: str = "trailing"
    # "local" keeps turn classification in-process (no added latency); "model" spends
    # a second serial LLM call per turn for better accuracy on unusual phrasing.
    turn_analyzer: str = "local"
    # codemix keeps English words in Latin script and Tamil in Tamil script, which
    # matches how callers actually speak; it applies to final transcripts only.
    asr_mode: str = "codemix"
    input_sample_rate: int = 16000
    asr_silence_ms: int = 300
    # Realtime recognition is billed per second of audio streamed, and most of a call
    # is not speech: a recorded 177-second call sent 177 seconds, 64% of it silence.
    # The gate keeps streaming for this long after the caller stops, then withholds
    # capture until they speak again. It must outlast `asr_silence_ms`, which is the
    # trailing silence Sarvam needs to hear before it will finalize a transcript.
    # Zero streams everything, as before.
    asr_gate_hangover_ms: int = 800
    # Capture kept from just before speech was detected and sent when the gate opens,
    # so the first syllable of a turn is not cut off the transcript.
    asr_gate_pre_roll_ms: int = 320
    # Barge-in during agent speech triggers on the first partial transcript that carries
    # real words, not on the raw VAD energy onset. Residual echo survives even OS-level
    # cancellation and can trip the recognizer's onset, so waiting for transcribed words
    # keeps the agent from interrupting itself on an open speaker. False restores the
    # onset trigger, which needs a headset. Realtime ASR path only; the REST path keeps
    # Silero's own onset, which is already energy- and duration-gated.
    barge_in_on_partial: bool = True
    # A partial shorter than this many non-space characters is treated as noise and does
    # not trigger barge-in. Raise it if residual echo produces short spurious partials.
    barge_in_min_partial_chars: int = 2
    tts_codec: str = "wav"
    # bulbul:v3 accepts pace 0.5-2.0 and temperature 0-1; it has no pitch/loudness.
    # Sarvam's production guidance for support calls is a pace of 0.9-0.95, and a
    # temperature of 0.3-0.5 where the words are regulated and carry amounts. This runs
    # at 0.6 instead, for a more expressive delivery - questions especially, which came
    # out flat on a live Tamil call - at the cost of emphasis on a rupee figure
    # varying more from one reading to the next.
    tts_pace: float = 1
    tts_temperature: float = 0.6
    # Sarvam's own voice-agent guidance: 30 is the floor and the fastest first byte,
    # and 150 keeps a barge-in from having to wait out a long server-side chunk.
    tts_min_buffer_size: int = 30
    tts_max_chunk_length: int = 150
    # How much text a synthesis segment must hold before it may be split at a full
    # stop. A short reply is spoken as one continuous line rather than as two
    # utterances with a round trip of silence between them.
    tts_segment_min_chars: int = 200
    # Seconds of silence from the caller, with nothing playing, before the agent asks
    # whether they are still on the line; 0 never asks. After `idle_prompt_limit`
    # unanswered check-ins the call closes politely and hangs up.
    idle_prompt_seconds: float = 5.0
    idle_prompt_limit: int = 2
    # A reply that has not started this long after the caller stopped gets the typing
    # sound under the wait. A faster one gets nothing, so a quick answer never blips.
    thinking_sound_delay_seconds: float = 0.7
    # How long the typing plays after "I'll note that down", before the closing line.
    note_typing_seconds: float = 1.8
    max_calls: int = 32
    max_provider_requests: int = 16
    call_timeout_seconds: float = 1800
    turn_timeout_seconds: float = 60
    request_timeout_seconds: float = 30
    persistence_timeout_seconds: float = 10
    session_ttl_seconds: int = 86400
    max_turns: int = 100
    max_history_messages: int = 40
    max_reply_chars: int = 8000
    minimum_promise_dpd: int = 1
    # How far out a payment date may be taken without asking once for an earlier
    # one, counting the call date itself. Ten days per the supplied Bucket X
    # configuration; an outside-window date is still accepted after that one ask.
    max_ptp_window: int = 10
    # Per-call usage and duration records, one set of files per day. Set the
    # directory to an empty string to record nothing.
    usage_log_dir: str = "output/usage"
    redis_url: str = field(default="redis://localhost:6379/0", repr=False)
    postgres_dsn: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        for value in (
            self.max_calls,
            self.max_provider_requests,
            self.call_timeout_seconds,
            self.turn_timeout_seconds,
            self.request_timeout_seconds,
            self.persistence_timeout_seconds,
            self.session_ttl_seconds,
            self.max_turns,
            self.max_history_messages,
            self.max_reply_chars,
            self.minimum_promise_dpd,
            self.max_ptp_window,
            self.asr_silence_ms,
            self.tts_min_buffer_size,
            self.tts_max_chunk_length,
            self.tts_segment_min_chars,
        ):
            if value <= 0:
                raise ValueError("Worker limits and deadlines must be positive")
        if min(self.asr_gate_hangover_ms, self.asr_gate_pre_roll_ms) < 0:
            raise ValueError("Silence gate windows cannot be negative")
        if (
            min(
                self.idle_prompt_seconds,
                self.idle_prompt_limit,
                self.thinking_sound_delay_seconds,
                self.note_typing_seconds,
            )
            < 0
        ):
            raise ValueError("Check-in and typing-sound timings cannot be negative")
        if self.barge_in_min_partial_chars < 0:
            raise ValueError("The barge-in partial threshold cannot be negative")
        if 0 < self.asr_gate_hangover_ms <= self.asr_silence_ms:
            raise ValueError(
                "The silence gate must keep streaming for longer than the recognizer "
                "needs to end an utterance, or no final transcript is ever produced"
            )
        if self.max_history_messages < 2:
            raise ValueError("History must hold at least one conversation turn")
        if self.output_sample_rate not in (8000, 16000, 22050, 24000):
            raise ValueError("Unsupported synthesis sample rate")
        if self.input_sample_rate not in (8000, 16000):
            raise ValueError("Realtime recognition accepts only 8 kHz or 16 kHz input")
        if {self.asr_transport, self.tts_transport} - {"realtime", "rest"}:
            raise ValueError("Provider transports must be 'realtime' or 'rest'")
        if not self.agent_name.strip():
            raise ValueError("The agent must introduce itself by name on every call")
        if self.turn_analyzer not in ("local", "model"):
            raise ValueError("Turn analyzer must be 'local' or 'model'")
        if self.turn_prompt_position not in ("trailing", "leading"):
            raise ValueError("Turn prompt position must be 'trailing' or 'leading'")
        if not 0.5 <= self.tts_pace <= 2.0:
            raise ValueError("bulbul:v3 accepts a speech pace between 0.5 and 2.0")
        if not 0 <= self.tts_temperature <= 1:
            raise ValueError("bulbul:v3 accepts a synthesis temperature between 0 and 1")

    @classmethod
    def from_env(cls) -> "Settings":
        """Read process environment; return validated settings without loading .env."""
        return cls(
            sarvam_api_key=os.getenv("SARVAM_API_KEY", ""),
            asr_provider=os.getenv("ASR_PROVIDER", "sarvam"),
            llm_provider=os.getenv("LLM_PROVIDER", "sarvam"),
            tts_provider=os.getenv("TTS_PROVIDER", "sarvam"),
            asr_model=os.getenv("SARVAM_ASR_MODEL", "saaras:v3"),
            llm_model=os.getenv("SARVAM_LLM_MODEL", "sarvam-105b-conversations"),
            tts_model=os.getenv("SARVAM_TTS_MODEL", "bulbul:v3"),
            # Sarvam's speaker names are case-sensitive and lowercase; people type "Rohan".
            speaker=os.getenv("SARVAM_SPEAKER", "Rohan").strip().lower(),
            agent_name=os.getenv("AGENT_NAME", AGENT_NAME),
            output_sample_rate=int(os.getenv("OUTPUT_SAMPLE_RATE", "16000")),
            asr_transport=os.getenv("ASR_TRANSPORT", "realtime"),
            tts_transport=os.getenv("TTS_TRANSPORT", "realtime"),
            asr_realtime_model=os.getenv("SARVAM_ASR_REALTIME_MODEL", "saaras:v3-realtime"),
            turn_analyzer=os.getenv("TURN_ANALYZER", "local"),
            turn_prompt_position=os.getenv("TURN_PROMPT_POSITION", "trailing"),
            asr_mode=os.getenv("SARVAM_ASR_MODE", "codemix"),
            input_sample_rate=int(os.getenv("INPUT_SAMPLE_RATE", "16000")),
            asr_silence_ms=int(os.getenv("ASR_SILENCE_MS", "300")),
            asr_gate_hangover_ms=int(os.getenv("ASR_GATE_HANGOVER_MS", "800")),
            asr_gate_pre_roll_ms=int(os.getenv("ASR_GATE_PRE_ROLL_MS", "320")),
            barge_in_on_partial=os.getenv("BARGE_IN_ON_PARTIAL", "true").strip().lower()
            in ("1", "true", "yes"),
            barge_in_min_partial_chars=int(os.getenv("BARGE_IN_MIN_PARTIAL_CHARS", "2")),
            tts_codec=os.getenv("SARVAM_TTS_CODEC", "wav"),
            tts_pace=float(os.getenv("TTS_PACE", "0.95")),
            tts_temperature=float(os.getenv("TTS_TEMPERATURE", "0.6")),
            tts_min_buffer_size=int(os.getenv("TTS_MIN_BUFFER_SIZE", "30")),
            tts_max_chunk_length=int(os.getenv("TTS_MAX_CHUNK_LENGTH", "150")),
            tts_segment_min_chars=int(os.getenv("TTS_SEGMENT_MIN_CHARS", "200")),
            idle_prompt_seconds=float(os.getenv("IDLE_PROMPT_SECONDS", "5")),
            idle_prompt_limit=int(os.getenv("IDLE_PROMPT_LIMIT", "2")),
            thinking_sound_delay_seconds=float(os.getenv("THINKING_SOUND_DELAY_SECONDS", "0.7")),
            note_typing_seconds=float(os.getenv("NOTE_TYPING_SECONDS", "1.8")),
            max_calls=int(os.getenv("MAX_CALLS", "32")),
            max_provider_requests=int(os.getenv("MAX_PROVIDER_REQUESTS", "16")),
            call_timeout_seconds=float(os.getenv("CALL_TIMEOUT_SECONDS", "1800")),
            turn_timeout_seconds=float(os.getenv("TURN_TIMEOUT_SECONDS", "60")),
            request_timeout_seconds=float(os.getenv("REQUEST_TIMEOUT_SECONDS", "30")),
            persistence_timeout_seconds=float(os.getenv("PERSISTENCE_TIMEOUT_SECONDS", "10")),
            session_ttl_seconds=int(os.getenv("SESSION_TTL_SECONDS", "86400")),
            max_turns=int(os.getenv("MAX_TURNS", "100")),
            max_history_messages=int(os.getenv("MAX_HISTORY_MESSAGES", "40")),
            max_reply_chars=int(os.getenv("MAX_REPLY_CHARS", "8000")),
            minimum_promise_dpd=int(os.getenv("MINIMUM_PROMISE_DPD", "1")),
            max_ptp_window=int(os.getenv("MAX_PTP_WINDOW", "10")),
            usage_log_dir=os.getenv("USAGE_LOG_DIR", "output/usage"),
            redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
            postgres_dsn=os.getenv("POSTGRES_DSN", ""),
        )
