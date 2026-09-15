"""Small PyAudio boundary: one native duplex callback and one playback lock."""

import asyncio
import logging
import queue
import random
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    import pyaudio

from tools.demo.recorder import CallRecorder
from voice_agent.shared.audio import from_wav
from voice_agent.shared.models import Audio

_LOG = logging.getLogger(__name__)

# Keyboard typing, looped under a pause while the agent works something out. The
# NOTICE beside it carries the recording's licence.
TYPING_SOUND = Path(__file__).resolve().parent / "sounds" / "keyboard-typing.wav"
# How long the typing takes to fade in or out: 60 ms at 16 kHz, enough that it never
# clicks on or off.
_BED_FADE_SAMPLES = 960


def typing_sound() -> Audio:
    """Return the bundled typing recording as 16 kHz mono PCM."""
    audio = from_wav(TYPING_SOUND.read_bytes())
    if audio.sample_rate != 16000:
        raise ValueError("The typing sound must be 16 kHz to play on the demo device")
    return audio


class PlaybackBuffer:
    """Bounded PCM buffer shared by asyncio output and the native audio callback."""

    def __init__(self, capacity_bytes: int = 32000) -> None:
        """Allocate at most one second of 16 kHz output by default."""
        self._capacity = capacity_bytes
        self._data = bytearray()
        self._lock = threading.Lock()
        self._generation = 0
        self._sounded_at = 0.0
        # The typing bed: its samples, where the loop has got to, the volume it plays at,
        # and the gain it is at now versus the gain it is fading towards.
        self._bed = np.zeros(0, dtype=np.float32)
        self._bed_at = 0
        self._bed_volume = 0.0
        self._bed_gain = 0.0
        self._bed_target = 0.0

    @property
    def generation(self) -> int:
        """Return the output generation; clear invalidates every prior writer."""
        with self._lock:
            return self._generation

    @property
    def empty(self) -> bool:
        """Return whether the callback has consumed all queued PCM."""
        with self._lock:
            return not self._data

    def write(self, pcm: bytes, generation: int) -> bool:
        """Append if capacity and generation match; otherwise signal backpressure."""
        with self._lock:
            if generation != self._generation or len(self._data) + len(pcm) > self._capacity:
                return False
            self._data.extend(pcm)
            return True

    def read(self, count: int) -> bytes:
        """Consume output and pad underruns with silence, or with the typing bed while on.

        Never blocks for a producer. The bed only ever fills the padding, so it is heard
        under a pause and never over the agent, and it does not count as the agent
        sounding: the echo guard keeps listening to a caller who talks over the typing.
        """
        with self._lock:
            data = bytes(self._data[:count])
            del self._data[:count]
            if data:
                self._sounded_at = time.monotonic()
                # The fade keeps moving under speech, so a bed stopped as the voice
                # starts has gone by the next pause instead of opening it at full volume.
                self._ramp(len(data) // 2)
            if not self._bed_target and not self._bed_gain:
                return data.ljust(count, b"\0")
            return data + self._bed_padding(count - len(data))

    def _ramp(self, samples: int) -> np.ndarray:
        """Return the bed's gain for the next samples, moving it towards its target."""
        step = (self._bed_volume or 1.0) / _BED_FADE_SAMPLES
        steps = np.arange(1, samples + 1, dtype=np.float32) * step
        if self._bed_target >= self._bed_gain:
            gains = np.minimum(self._bed_gain + steps, self._bed_target)
        else:
            gains = np.maximum(self._bed_gain - steps, self._bed_target)
        if samples:
            self._bed_gain = float(gains[-1])
        return gains

    def _bed_padding(self, size: int) -> bytes:
        """Return `size` bytes of the looping bed at its current gain, fading as it goes."""
        samples = size // 2
        gains = self._ramp(samples)
        if not self._bed.size or not samples:
            return b"\0" * size
        index = (self._bed_at + np.arange(samples)) % self._bed.size
        self._bed_at = int((self._bed_at + samples) % self._bed.size)
        mixed = np.clip(self._bed[index] * gains, -32768, 32767).astype("<i2")
        return mixed.tobytes() + b"\0" * (size % 2)

    def load_bed(self, pcm: bytes, volume: float) -> None:
        """Keep the sound to loop under pauses, and the volume to play it at, 0 to 1."""
        with self._lock:
            self._bed = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32)
            self._bed_volume = min(max(volume, 0.0), 1.0)

    def start_bed(self) -> bool:
        """Fade the bed in under any pause from now on; return whether there is one."""
        with self._lock:
            if not self._bed.size or not self._bed_volume:
                return False
            if not self._bed_gain:
                # Somewhere new in the recording each time, so no two pauses sound alike.
                self._bed_at = random.randrange(self._bed.size)
            self._bed_target = self._bed_volume
            return True

    def stop_bed(self) -> None:
        """Fade the bed out over the next pause or stretch of speech."""
        with self._lock:
            self._bed_target = 0.0

    def sounded_within(self, seconds: float) -> bool:
        """Report whether agent PCM reached the hardware within the last `seconds`."""
        with self._lock:
            return bool(self._sounded_at) and time.monotonic() - self._sounded_at < seconds

    def clear(self) -> None:
        """Drop queued output, invalidate any pending playback writer, and stop the bed.

        The last frame handed to the hardware is still on its way to the speaker,
        so the sounding timestamp deliberately survives an interrupt. The typing stops
        at once rather than fading: the caller is the one talking now.
        """
        with self._lock:
            self._data.clear()
            self._generation += 1
            self._bed_target = 0.0
            self._bed_gain = 0.0


class PyAudioDevice:
    """16 kHz mono duplex device. Opening it is a demo startup operation only."""

    def __init__(
        self,
        input_device: Optional[int] = None,
        output_device: Optional[int] = None,
        recorder: Optional[CallRecorder] = None,
    ) -> None:
        """Remember selected hardware IDs and any call recorder; opens no hardware or models."""
        self._input_device = input_device
        self._output_device = output_device
        self._recorder = recorder
        self._capture: queue.Queue[bytes] = queue.Queue(maxsize=64)
        self._playback = PlaybackBuffer()
        self._failure: queue.Queue[str] = queue.Queue(maxsize=1)
        self._audio: Optional["pyaudio.PyAudio"] = None
        self._stream: Optional["pyaudio.Stream"] = None

    def start(self) -> None:
        """Open local hardware once; no network I/O. Requires the demo's prior consent."""
        import pyaudio

        if self._audio is not None:
            raise RuntimeError("Audio device is already open")
        self._audio = pyaudio.PyAudio()
        try:
            input_info = (
                self._audio.get_default_input_device_info()
                if self._input_device is None
                else self._audio.get_device_info_by_index(self._input_device)
            )
            output_info = (
                self._audio.get_default_output_device_info()
                if self._output_device is None
                else self._audio.get_device_info_by_index(self._output_device)
            )
            _LOG.info("Microphone device: %s (%s)", input_info["index"], input_info["name"])
            _LOG.info("Speaker device: %s (%s)", output_info["index"], output_info["name"])
            self._stream = self._audio.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=16000,
                input=True,
                output=True,
                frames_per_buffer=512,
                input_device_index=self._input_device,
                output_device_index=self._output_device,
                stream_callback=self._callback,
            )
        except BaseException:
            self.close()
            raise

    def _callback(
        self, incoming: bytes, frame_count: int, time_info: Mapping[str, float], status: int
    ) -> Tuple[bytes, int]:
        import pyaudio

        try:
            if status & pyaudio.paInputOverflow:
                raise RuntimeError(
                    "Microphone overflow; restart the demo instead of dropping speech"
                )
            self._capture.put_nowait(incoming)
        except (queue.Full, RuntimeError):
            try:
                self._failure.put_nowait("Audio capture overflow; call stopped")
            except queue.Full:
                pass
            return bytes(frame_count * 2), pyaudio.paAbort
        outgoing = self._playback.read(frame_count * 2)
        if self._recorder is not None:
            # The raw microphone, before any echo guard mutes it, beside exactly what the
            # speaker is handed - the typing sound included.
            self._recorder.capture(incoming, outgoing)
        return outgoing, pyaudio.paContinue

    def _check(self) -> None:
        try:
            raise RuntimeError(self._failure.get_nowait())
        except queue.Empty:
            pass
        if self._stream is None or not self._stream.is_active():
            raise ConnectionError("Audio device is disconnected")

    async def read(self) -> Audio:
        """Wait for captured PCM using bounded polling; no per-read worker thread."""
        while True:
            self._check()
            try:
                return Audio(self._capture.get_nowait())
            except queue.Empty:
                await asyncio.sleep(0.005)

    def output_active(self, hangover_seconds: float) -> bool:
        """Report whether the speaker is still audible, including acoustic travel time."""
        return self._playback.sounded_within(hangover_seconds)

    async def play(self, audio: Audio) -> None:
        """Queue PCM, waiting only for buffer room so streamed chunks join seamlessly.

        Draining to empty here would leave a silent gap at every chunk boundary, which
        a streaming synthesizer produces several times a second. Call drain() once at
        the end of a segment to wait for it to actually be heard.
        """
        if audio.sample_rate != 16000:
            raise ValueError("Microphone demo requires OUTPUT_SAMPLE_RATE=16000")
        generation = self._playback.generation
        for offset in range(0, len(audio.pcm), 1024):
            chunk = audio.pcm[offset : offset + 1024]
            while not self._playback.write(chunk, generation):
                self._check()
                if generation != self._playback.generation:
                    raise asyncio.CancelledError
                await asyncio.sleep(0.005)

    async def drain(self) -> None:
        """Wait until every queued sample has been handed to the hardware."""
        generation = self._playback.generation
        while not self._playback.empty:
            self._check()
            if generation != self._playback.generation:
                raise asyncio.CancelledError
            await asyncio.sleep(0.005)

    def interrupt(self) -> None:
        """Clear buffered PCM; the frame already handed to hardware cannot be recalled."""
        self._playback.clear()

    def load_bed(self, audio: Audio, volume: float) -> None:
        """Keep a 16 kHz sound to loop under pauses on request, at this volume (0 to 1)."""
        if audio.sample_rate != 16000:
            raise ValueError("The demo device plays only 16 kHz audio")
        self._playback.load_bed(audio.pcm, volume)

    def start_bed(self) -> bool:
        """Play the loaded sound under any pause; return whether one is loaded."""
        return self._playback.start_bed()

    def stop_bed(self) -> None:
        """Fade the looped sound out."""
        self._playback.stop_bed()

    def close(self) -> None:
        """Stop native callbacks and release local devices; safe to repeat."""
        self.interrupt()
        try:
            if self._stream is not None:
                try:
                    self._stream.stop_stream()
                finally:
                    self._stream.close()
        finally:
            self._stream = None
            if self._audio is not None:
                self._audio.terminate()
                self._audio = None


def list_devices() -> None:
    """Print device names and indices without opening a microphone stream."""
    import pyaudio

    audio = pyaudio.PyAudio()
    try:
        for index in range(audio.get_device_count()):
            info = audio.get_device_info_by_index(index)
            print(
                index,
                info["name"],
                "inputs:",
                info["maxInputChannels"],
                "outputs:",
                info["maxOutputChannels"],
            )
    finally:
        audio.terminate()
