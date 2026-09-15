"""Local microphone transport; telephony and provider code do not import PyAudio."""

import asyncio
from typing import Optional, Union

from tools.demo.audio_device import PyAudioDevice
from tools.demo.recorder import CallRecorder
from voice_agent.shared.models import Audio, CallerInput, SpeechStarted
from voice_agent.transports.vad import VadSegmenter, VadSettings


class MicrophoneTransport:
    """Run capture/VAD continuously, muting only what the echo guard covers."""

    def __init__(
        self, device: PyAudioDevice, vad: VadSegmenter, echo_guard_seconds: float = 0.0
    ) -> None:
        """Accept one owned device and per-call segmenter; allocate a bounded event queue."""
        self._device = device
        self._vad = vad
        self._echo_guard_seconds = echo_guard_seconds
        self._events: asyncio.Queue[Union[CallerInput, SpeechStarted, Exception]] = asyncio.Queue(
            maxsize=8
        )
        self._capture: Optional[asyncio.Task[None]] = None

    @classmethod
    async def open(
        cls,
        input_device: Optional[int] = None,
        output_device: Optional[int] = None,
        vad_settings: VadSettings = VadSettings(),
        echo_guard_seconds: float = 0.0,
        typing: Optional[Audio] = None,
        typing_volume: float = 0.3,
        recorder: Optional[CallRecorder] = None,
    ) -> "MicrophoneTransport":
        """Initialize local VAD and hardware after the CLI obtains explicit consent.

        `typing` is the sound played under a pause while the agent works; None plays
        nothing there. `recorder`, when given, keeps both sides of the call as heard.
        """
        vad = await VadSegmenter.create(vad_settings)
        device = PyAudioDevice(input_device, output_device, recorder)
        if typing is not None:
            device.load_bed(typing, typing_volume)
        device.start()
        transport = cls(device, vad, echo_guard_seconds)
        transport._capture = asyncio.create_task(transport._pump())
        return transport

    @property
    def wants_audio(self) -> bool:
        """The live demo always plays generated speech."""
        return True

    async def _pump(self) -> None:
        """Segment captured PCM, substituting silence while the speaker is audible.

        Silero cannot tell the caller from our own playback leaking back in through
        an open speaker, so without this guard every reply barges in on itself.
        """
        try:
            while True:
                packet = await self._device.read()
                if self._echo_guard_seconds and self._device.output_active(
                    self._echo_guard_seconds
                ):
                    packet = Audio(bytes(len(packet.pcm)), packet.sample_rate)
                for event in await self._vad.feed_events(packet):
                    self._events.put_nowait(event)
        except Exception as exc:
            # Fail visibly on overflow; dropping audio silently corrupts evidence.
            while not self._events.empty():
                self._events.get_nowait()
            self._events.put_nowait(exc)

    async def receive(self) -> Union[CallerInput, SpeechStarted]:
        """Return caller onset or completed audio; surface capture errors to the manager."""
        event = await self._events.get()
        if isinstance(event, Exception):
            raise event
        return event

    async def send_text(self, text: str) -> None:
        """Show a fully delivered spoken segment on the local console."""
        print("Agent:", text, flush=True)

    async def send_audio(self, audio: Audio) -> None:
        """Play PCM with backpressure while capture continues independently."""
        await self._device.play(audio)

    async def drain(self) -> None:
        """Wait until queued speech has actually been played on this call's device."""
        await self._device.drain()

    async def interrupt(self) -> None:
        """Stop queued speech immediately, affecting only this call's local device."""
        self._device.interrupt()

    async def set_thinking(self, active: bool) -> bool:
        """Play the typing sound under the pause, or fade it out; report whether it plays."""
        if not active:
            self._device.stop_bed()
            return False
        return self._device.start_bed()

    async def close(self) -> None:
        """Cancel and drain capture before releasing hardware; safe to repeat."""
        if self._capture is not None:
            self._capture.cancel()
            await asyncio.gather(self._capture, return_exceptions=True)
            self._capture = None
        self._device.close()
