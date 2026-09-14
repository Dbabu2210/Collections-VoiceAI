"""Deterministic transport for integration tests and explicitly scripted calls."""

from typing import List, Optional, Sequence

from voice_agent.shared.models import Audio, CallerInput


class ScriptedTransport:
    """Consume supplied utterances and collect generated text/PCM in memory."""

    def __init__(self, inputs: Sequence[CallerInput], wants_audio: bool = False) -> None:
        """Accept finite scripted input and whether to request speech synthesis."""
        self._inputs = iter(inputs)
        self._wants_audio = wants_audio
        self.text: List[str] = []
        self.audio: List[Audio] = []
        # Every request to start or stop the typing sound, in order.
        self.thinking: List[bool] = []
        self.closed = False

    @property
    def wants_audio(self) -> bool:
        """Return whether this scripted run requests generated audio."""
        return self._wants_audio

    async def receive(self) -> Optional[CallerInput]:
        """Return the next scripted utterance, or None at end of input."""
        if self.closed:
            return None
        return next(self._inputs, None)

    async def send_text(self, text: str) -> None:
        """Collect a complete spoken text segment for inspection."""
        self.text.append(text)

    async def send_audio(self, audio: Audio) -> None:
        """Collect an ordered PCM segment for inspection or WAV export."""
        self.audio.append(audio)

    async def close(self) -> None:
        """Mark the transport closed; repeated calls have no effect."""
        self.closed = True

    async def interrupt(self) -> None:
        """No playback queue exists in the scripted transport."""

    async def drain(self) -> None:
        """Collected audio is never played, so there is nothing to wait for."""

    async def set_thinking(self, active: bool) -> bool:
        """Record the request; a scripted call has no sound to play, so none plays."""
        self.thinking.append(active)
        return False
