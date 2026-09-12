"""Audio the providers can use: WAV conversion, and the gate on what is worth sending.

The two halves are independent. `to_wav`/`from_wav` are the explicit conversion
between provider WAV containers and internal PCM. `SilenceGate` is a cost control:
realtime recognition is billed by the second of audio streamed, and most of a phone
call is not speech - the caller listening, the gaps between turns, and the agent's
own speaking time - so those seconds are held back rather than paid for.
"""

import io
import wave
from array import array
from collections import deque
from typing import Deque, List, Tuple

from voice_agent.shared.models import Audio

# Below this 16-bit peak a packet carries no usable speech. Deliberately above
# absolute zero: an idle microphone floor is not silence in the arithmetic sense.
SILENCE_PEAK = 400


def peak_amplitude(pcm: bytes) -> int:
    """Return the largest absolute sample in one PCM packet, or zero if empty."""
    if len(pcm) < 2:
        return 0
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) - len(pcm) % 2])
    return max(max(samples), -min(samples))


class SilenceGate:
    """Withhold captured packets a metered recognizer would charge for and not use.

    A recorded 177-second call streamed 177 seconds to Sarvam, 64% of it silence:
    the caller listening to the agent, the gaps between turns, and - on an open
    speaker - the packets of digital zeros the echo guard substitutes while the agent
    itself is talking. Every one of those seconds is billed.

    The gate opens on the first packet loud enough to be speech and closes again a
    fixed hangover after the last one. Two things make that safe to do to a live
    stream:

    - **Pre-roll.** The packets just before the onset are held and sent when the gate
      opens, so recognition still hears the start of the word that opened it.
    - **A hangover longer than the recognizer's own endpointing window.** Sarvam
      decides where an utterance ends from the silence it hears after it, so it has
      to keep hearing that silence. A hangover shorter than `silence_duration_ms`
      would leave the final transcript unsent and the caller's turn unanswered, which
      is why `Settings` refuses that combination.

    This is a cost control and not a VAD: it never decides where a turn ends, and one
    instance belongs to exactly one stream because the open/closed state is that
    stream's.
    """

    def __init__(
        self,
        hangover_seconds: float = 0.8,
        pre_roll_seconds: float = 0.32,
        threshold: int = SILENCE_PEAK,
    ) -> None:
        """Accept the trailing-silence and pre-roll windows; zero hangover disables it."""
        if hangover_seconds < 0 or pre_roll_seconds < 0 or threshold <= 0:
            raise ValueError("Silence gate windows must not be negative")
        self._hangover = hangover_seconds
        self._pre_roll = pre_roll_seconds
        self._threshold = threshold
        self._held: Deque[Audio] = deque()
        self._held_seconds = 0.0
        self._silence_seconds = 0.0
        self._open = False

    @property
    def enabled(self) -> bool:
        """Report whether anything is withheld at all; a zero hangover passes everything."""
        return self._hangover > 0

    def push(self, audio: Audio) -> Tuple[List[Audio], float]:
        """Return the packets to send now, and the seconds withheld for good.

        The withheld figure counts only audio that will never be sent, so pre-roll
        held back and then released on the next word is not counted as saved.
        """
        if not self.enabled:
            return [audio], 0.0
        if peak_amplitude(audio.pcm) >= self._threshold:
            self._silence_seconds = 0.0
            if self._open:
                return [audio], 0.0
            # Onset: the pre-roll goes out ahead of the packet that opened the gate.
            self._open = True
            released = [*self._held, audio]
            self._held.clear()
            self._held_seconds = 0.0
            return released, 0.0
        if self._open:
            self._silence_seconds += audio.duration_seconds
            if self._silence_seconds >= self._hangover:
                self._open = False
                self._silence_seconds = 0.0
            return [audio], 0.0
        return [], self._hold(audio)

    def _hold(self, audio: Audio) -> float:
        """Keep one silent packet as pre-roll; return what that pushed out for good."""
        self._held.append(audio)
        self._held_seconds += audio.duration_seconds
        dropped = 0.0
        while len(self._held) > 1 and self._held_seconds - self._held[0].duration_seconds >= (
            self._pre_roll
        ):
            evicted = self._held.popleft()
            self._held_seconds -= evicted.duration_seconds
            dropped += evicted.duration_seconds
        return dropped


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
