"""Keep both sides of a demo call and save them as one WAV that reviewers can listen to."""

from pathlib import Path
from typing import List, Optional

import numpy as np

from voice_agent.shared.audio import to_wav
from voice_agent.shared.models import Audio

# The demo device is 16 kHz mono 16-bit in both directions.
_SAMPLE_RATE = 16000


class CallRecorder:
    """Collect the caller's microphone and the agent's speaker output, callback by callback.

    `capture` runs on PortAudio's realtime thread, where a slow callback aborts the
    stream, so it only appends. Mixing and the file write wait for `save`, once the
    stream has closed.
    """

    def __init__(self) -> None:
        """Start with nothing captured."""
        self._caller: List[bytes] = []
        self._agent: List[bytes] = []

    def capture(self, caller: bytes, agent: bytes) -> None:
        """Keep one callback's raw microphone frames and the output handed to the speaker."""
        self._caller.append(caller)
        self._agent.append(agent)

    @property
    def seconds(self) -> float:
        """Return how long the captured call is; the sides are appended in step, so one will do."""
        return sum(len(frame) for frame in self._agent) / 2 / _SAMPLE_RATE

    def save(self, destination: Path) -> Optional[Path]:
        """Write the call as one mono WAV with both voices mixed; None if nothing was captured.

        The agent side already carries the typing sound, and the microphone side is raw,
        from before the echo guard mutes it, so talking over the agent is kept. A loud
        overlap clips instead of wrapping round into a click.
        """
        caller = b"".join(self._caller)
        agent = b"".join(self._agent)
        length = min(len(caller), len(agent)) // 2
        if not length:
            return None
        mixed = np.frombuffer(caller[: length * 2], dtype="<i2").astype(np.int32)
        mixed += np.frombuffer(agent[: length * 2], dtype="<i2")
        pcm = np.clip(mixed, -32768, 32767).astype("<i2").tobytes()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".wav.tmp")
        temporary.write_bytes(to_wav(Audio(pcm, _SAMPLE_RATE)))
        temporary.replace(destination)
        return destination
