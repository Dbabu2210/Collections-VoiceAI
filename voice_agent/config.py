"""Environment configuration read once at the application composition root."""

import os
from dataclasses import dataclass, field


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
    speaker: str = "aditya"
    output_sample_rate: int = 16000
    # "realtime" uses Sarvam's WebSocket endpoints; "rest" keeps the request/response
    # path with local Silero VAD. Never run both VAD implementations on one stream.
    asr_transport: str = "realtime"
    tts_transport: str = "realtime"
    asr_realtime_model: str = "saaras:v3-realtime"
    # "local" keeps turn classification in-process (no added latency); "model" spends
    # a second serial LLM call per turn for better accuracy on unusual phrasing.
    turn_analyzer: str = "local"
    # codemix keeps English words in Latin script and Tamil in Tamil script, which
    # matches how callers actually speak; it applies to final transcripts only.
    asr_mode: str = "codemix"
    input_sample_rate: int = 16000
    asr_silence_ms: int = 300
    tts_codec: str = "wav"
    # bulbul:v3 accepts pace 0.5-2.0 and temperature 0-1; it has no pitch/loudness.
    tts_pace: float = 1.0
    tts_temperature: float = 0.6
    tts_min_buffer_size: int = 30
    tts_max_chunk_length: int = 150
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
            self.asr_silence_ms,
            self.tts_min_buffer_size,
            self.tts_max_chunk_length,
        ):
            if value <= 0:
                raise ValueError("Worker limits and deadlines must be positive")
        if self.max_history_messages < 2:
            raise ValueError("History must hold at least one conversation turn")
        if self.output_sample_rate not in (8000, 16000, 22050, 24000):
            raise ValueError("Unsupported synthesis sample rate")
        if self.input_sample_rate not in (8000, 16000):
            raise ValueError("Realtime recognition accepts only 8 kHz or 16 kHz input")
        if {self.asr_transport, self.tts_transport} - {"realtime", "rest"}:
            raise ValueError("Provider transports must be 'realtime' or 'rest'")
        if self.turn_analyzer not in ("local", "model"):
            raise ValueError("Turn analyzer must be 'local' or 'model'")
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
            speaker=os.getenv("SARVAM_SPEAKER", "priya"),
            output_sample_rate=int(os.getenv("OUTPUT_SAMPLE_RATE", "16000")),
            asr_transport=os.getenv("ASR_TRANSPORT", "realtime"),
            tts_transport=os.getenv("TTS_TRANSPORT", "realtime"),
            asr_realtime_model=os.getenv("SARVAM_ASR_REALTIME_MODEL", "saaras:v3-realtime"),
            turn_analyzer=os.getenv("TURN_ANALYZER", "local"),
            asr_mode=os.getenv("SARVAM_ASR_MODE", "codemix"),
            input_sample_rate=int(os.getenv("INPUT_SAMPLE_RATE", "16000")),
            asr_silence_ms=int(os.getenv("ASR_SILENCE_MS", "300")),
            tts_codec=os.getenv("SARVAM_TTS_CODEC", "wav"),
            tts_pace=float(os.getenv("TTS_PACE", "1.0")),
            tts_temperature=float(os.getenv("TTS_TEMPERATURE", "0.6")),
            tts_min_buffer_size=int(os.getenv("TTS_MIN_BUFFER_SIZE", "30")),
            tts_max_chunk_length=int(os.getenv("TTS_MAX_CHUNK_LENGTH", "150")),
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
            usage_log_dir=os.getenv("USAGE_LOG_DIR", "output/usage"),
            redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
            postgres_dsn=os.getenv("POSTGRES_DSN", ""),
        )
