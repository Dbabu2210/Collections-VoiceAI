"""Explicit conversion between provider WAV containers and internal PCM."""

import io
import wave

from voice_agent.shared.models import Audio


def to_wav(audio: Audio) -> bytes:
    """Accept mono PCM; return a complete WAV container at the same rate."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(audio.sample_rate)
        output.writeframes(audio.pcm)
    return buffer.getvalue()


def from_wav(data: bytes) -> Audio:
    """Accept a PCM WAV container; return mono 16-bit audio or raise ValueError."""
    with wave.open(io.BytesIO(data), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError("Expected mono 16-bit WAV audio")
        return Audio(source.readframes(source.getnframes()), source.getframerate())
