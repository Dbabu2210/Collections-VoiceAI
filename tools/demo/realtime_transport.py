"""Microphone transport backed by Sarvam's realtime recognition socket.

Local Silero VAD stays off here: Sarvam performs endpointing server-side, and two
detectors on one stream double-trigger speech onset. The REST demo path in
`transport.py` keeps the local segmenter.

On an open speaker the microphone also hears the agent, so the echo guard sends
silence while playback is audible. Set it to zero only on a headset or an
echo-cancelling input, where barge-in during agent speech is safe.
"""

import asyncio
from typing import List, Optional, Union

from tools.demo.audio_device import PyAudioDevice
from tools.demo.recorder import CallRecorder
from voice_agent.shared.models import Audio, CallerInput, PartialTranscript, SpeechStarted
from voice_agent.shared.ports import StreamingSpeechRecognizer, TranscriptionStream


class RealtimeMicrophoneTransport:
    """Stream capture to the recognizer continuously, muted while the echo guard holds."""

    def __init__(
        self,
        device: PyAudioDevice,
        recognizer: StreamingSpeechRecognizer,
        show_transcripts: bool = False,
        echo_guard_seconds: float = 0.0,
        barge_in_on_partial: bool = True,
        barge_in_min_partial_chars: int = 2,
    ) -> None:
        """Accept one owned device, the per-call channel factory, and display choice."""
        self._device = device
        self._recognizer = recognizer
        self._show_transcripts = show_transcripts
        self._echo_guard_seconds = echo_guard_seconds
        self._barge_in_on_partial = barge_in_on_partial
        self._barge_in_min_partial_chars = barge_in_min_partial_chars
        self._events: asyncio.Queue[
            Optional[Union[CallerInput, SpeechStarted, PartialTranscript, Exception]]
        ] = asyncio.Queue(maxsize=8)
        # Set while a partial is waiting in the queue, so at most one ever is.
        self._liveness_queued = False
        self._stream: Optional[TranscriptionStream] = None
        self._closer: Optional[asyncio.Task[None]] = None
        self._ready = asyncio.Event()

    @classmethod
    async def open(
        cls,
        recognizer: StreamingSpeechRecognizer,
        input_device: Optional[int] = None,
        output_device: Optional[int] = None,
        show_transcripts: bool = False,
        echo_guard_seconds: float = 0.0,
        barge_in_on_partial: bool = True,
        barge_in_min_partial_chars: int = 2,
        typing: Optional[Audio] = None,
        typing_volume: float = 0.3,
        recorder: Optional[CallRecorder] = None,
    ) -> "RealtimeMicrophoneTransport":
        """Connect the recognition socket, then start hardware after the CLI's consent.

        `typing` is the sound played under a pause while the agent works; None plays
        nothing there. `recorder`, when given, keeps both sides of the call as heard.
        """
        device = PyAudioDevice(input_device, output_device, recorder)
        if typing is not None:
            device.load_bed(typing, typing_volume)
        device.start()
        transport = cls(
            device,
            recognizer,
            show_transcripts,
            echo_guard_seconds,
            barge_in_on_partial,
            barge_in_min_partial_chars,
        )
        transport._closer = asyncio.create_task(transport._session())
        waiter = asyncio.ensure_future(transport._ready.wait())
        try:
            await asyncio.wait({waiter, transport._closer}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            waiter.cancel()
        if not transport._ready.is_set():
            await transport.close()
            raise RuntimeError("Realtime recognition channel failed to open")
        return transport

    async def _session(self) -> None:
        """Own the socket, the capture pump, and the event pump for one call."""
        pumps: List[asyncio.Task[None]] = []
        try:
            async with self._recognizer.open() as stream:
                self._stream = stream
                self._ready.set()
                pumps = [
                    asyncio.create_task(self._capture(stream)),
                    asyncio.create_task(self._receive(stream)),
                ]
                await asyncio.gather(*pumps)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Fail visibly: dropping audio or transcripts silently corrupts evidence.
            while not self._events.empty():
                self._events.get_nowait()
            self._events.put_nowait(exc)
        else:
            # The recognizer ended the session normally; drain and stop input.
            self._events.put_nowait(None)
        finally:
            for pump in pumps:
                pump.cancel()
            if pumps:
                await asyncio.gather(*pumps, return_exceptions=True)

    async def _capture(self, stream: TranscriptionStream) -> None:
        """Feed captured PCM, replacing it with silence while the speaker is audible.

        Sarvam's endpointing cannot tell the caller from our own playback leaking
        back in, so an open speaker would otherwise make every reply barge in on
        itself. The socket still receives a continuous stream at the same cadence.
        """
        while True:
            packet = await self._device.read()
            if self._echo_guard_seconds and self._device.output_active(self._echo_guard_seconds):
                packet = Audio(bytes(len(packet.pcm)), packet.sample_rate)
            await stream.feed(packet)

    async def _receive(self, stream: TranscriptionStream) -> None:
        """Display recognition as it arrives; forward turns, barge-in, and speech in progress.

        With barge_in_on_partial the raw VAD onset is shown but not forwarded: a
        SpeechStarted is queued instead on the first partial of an utterance that carries
        real words, once per onset. Residual echo trips the onset but rarely transcribes
        into words, so waiting for words keeps the agent from interrupting itself on an
        open speaker. The queued SpeechStarted is what Orchestrator.run cancels the reply
        on, so nothing in the orchestrator changes.
        """
        barge_in_armed = True
        async for event in stream.events():
            if isinstance(event, PartialTranscript):
                if self._show_transcripts:
                    # Overwrite in place: partials are revisions of the same utterance.
                    print("\r  … " + event.text[:100].ljust(100), end="", flush=True)
                words = len(event.text.strip()) >= self._barge_in_min_partial_chars
                if self._barge_in_on_partial and barge_in_armed and words:
                    barge_in_armed = False
                    await self._events.put(SpeechStarted())
                elif words and not self._liveness_queued:
                    # The caller is still talking. A live call asked "are you still on
                    # the call?" over a caller mid-way through a long sentence, because
                    # between the onset and the final nothing said they were still
                    # there. One waiting partial says it; more would only fill the queue
                    # a final transcript has to get through, so the rest are dropped.
                    self._events.put_nowait(event)
                    self._liveness_queued = True
                continue
            if isinstance(event, SpeechStarted):
                if self._show_transcripts:
                    print("\r  [speech started]".ljust(104), flush=True)
                if self._barge_in_on_partial:
                    # Wait for the first word instead of the raw energy onset.
                    continue
                await self._events.put(event)
                continue
            # A completed utterance. Re-arm only on a final chunk: a continued chunk is
            # still the same onset, and re-arming mid-utterance would let a later partial
            # cancel the fresh reply this chunk just started.
            if self._show_transcripts:
                detected = event.transcript.language if event.transcript else None
                print(
                    "\rCaller"
                    + (" (" + detected + ")" if detected else "")
                    + ": "
                    + (event.text or ""),
                    flush=True,
                )
            if not event.continues:
                barge_in_armed = True
            await self._events.put(event)

    @property
    def wants_audio(self) -> bool:
        """The live demo always plays generated speech."""
        return True

    async def receive(self) -> Optional[Union[CallerInput, SpeechStarted, PartialTranscript]]:
        """Return caller onset, speech still arriving, or a final transcript.

        Stream errors are surfaced to the manager.
        """
        event = await self._events.get()
        if isinstance(event, Exception):
            raise event
        if isinstance(event, PartialTranscript):
            self._liveness_queued = False
        return event

    async def set_language(self, language: str) -> None:
        """Re-arm recognition after the caller explicitly asks for another language."""
        if self._stream is not None:
            await self._stream.set_language(language)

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
        """Cancel the session, close the socket, then release hardware; safe to repeat."""
        if self._closer is not None:
            self._closer.cancel()
            await asyncio.gather(self._closer, return_exceptions=True)
            self._closer = None
            self._stream = None
        self._device.close()
