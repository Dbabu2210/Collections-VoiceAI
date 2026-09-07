"""Small PyAudio boundary: one native duplex callback and one playback lock."""

import asyncio
import logging
import queue
import threading
import time
from typing import TYPE_CHECKING, Mapping, Optional, Tuple

if TYPE_CHECKING:
    import pyaudio

from voice_agent.shared.models import Audio

_LOG = logging.getLogger(__name__)


class PlaybackBuffer:
    """Bounded PCM buffer shared by asyncio output and the native audio callback."""

    def __init__(self, capacity_bytes: int = 32000) -> None:
        """Allocate at most one second of 16 kHz output by default."""
        self._capacity = capacity_bytes
        self._data = bytearray()
        self._lock = threading.Lock()
        self._generation = 0
        self._sounded_at = 0.0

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
        """Consume output and pad underruns with silence; never block for a producer."""
        with self._lock:
            data = bytes(self._data[:count])
            del self._data[:count]
            if data:
                self._sounded_at = time.monotonic()
        return data.ljust(count, b"\0")

    def sounded_within(self, seconds: float) -> bool:
        """Report whether agent PCM reached the hardware within the last `seconds`."""
        with self._lock:
            return bool(self._sounded_at) and time.monotonic() - self._sounded_at < seconds

    def clear(self) -> None:
        """Drop queued output and invalidate any pending playback writer.

        The last frame handed to the hardware is still on its way to the speaker,
        so the sounding timestamp deliberately survives an interrupt.
        """
        with self._lock:
            self._data.clear()
            self._generation += 1


class PyAudioDevice:
    """16 kHz mono duplex device. Opening it is a demo startup operation only."""

    def __init__(
        self, input_device: Optional[int] = None, output_device: Optional[int] = None
    ) -> None:
        """Remember selected hardware IDs without opening hardware or loading models."""
        self._input_device = input_device
        self._output_device = output_device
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
        return self._playback.read(frame_count * 2), pyaudio.paContinue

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
