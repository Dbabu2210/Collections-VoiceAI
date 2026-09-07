"""Local Silero end-of-utterance detection for a future streaming transport.

Each segmenter owns an independent stateful Silero model. Model initialization
and inference run off the asyncio loop. Raw audio never passes through Redis.
"""

import asyncio
from dataclasses import dataclass
from typing import List, Protocol, Union

from voice_agent.shared.models import Audio, CallerInput, SpeechStarted


class FrameDetector(Protocol):
    """Stateful detector owned by exactly one audio stream."""

    def probability(self, frame: bytes) -> float:
        """Accept 512 mono PCM samples at 16 kHz; return speech probability."""
        ...

    def reset(self) -> None:
        """Reset recurrent state at an utterance boundary."""
        ...


class SileroFrameDetector:
    """Optional local VAD implementation; no ASR, LLM, or TTS weights."""

    def __init__(self) -> None:
        """Load a dedicated packaged Silero model; call off the event loop."""
        from silero_vad import load_silero_vad

        self._model = load_silero_vad()

    def probability(self, frame: bytes) -> float:
        """Convert one PCM frame to float samples and return speech probability."""
        import numpy as np
        import torch

        samples = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768.0
        with torch.inference_mode():
            return float(self._model(torch.from_numpy(samples), 16000).item())

    def reset(self) -> None:
        """Clear this call's Silero recurrent state."""
        self._model.reset_states()


@dataclass(frozen=True)
class VadSettings:
    """Segmentation limits matching Silero's 32 ms frames at 16 kHz."""

    threshold: float = 0.5
    silence_ms: int = 704
    min_speech_ms: int = 128
    pre_roll_ms: int = 256
    max_utterance_seconds: int = 20

    def __post_init__(self) -> None:
        if not 0 < self.threshold < 1:
            raise ValueError("VAD threshold must be between zero and one")
        if min(self.silence_ms, self.min_speech_ms, self.pre_roll_ms) <= 0:
            raise ValueError("VAD timing limits must be positive")
        if not 1 <= self.max_utterance_seconds <= 25:
            raise ValueError("Utterances must stay below the REST ASR duration limit")


class VadSegmenter:
    """Convert arbitrary PCM packet boundaries into bounded completed utterances.

    A transport creates one instance per call, awaits feed for every packet, and
    calls flush on normal disconnect. feed serializes inference, so no two
    threads access one detector concurrently.
    """

    def __init__(self, detector: FrameDetector, settings: VadSettings = VadSettings()) -> None:
        """Accept an exclusively owned detector and immutable segmentation limits."""
        self._detector = detector
        self._settings = settings
        self._pending = bytearray()
        self._utterance = bytearray()
        self._speech_frames = 0
        self._silence_frames = 0
        self._lock = asyncio.Lock()
        self._closed = False
        self._started = False
        self._continuation = False

    @classmethod
    async def create(cls, settings: VadSettings = VadSettings()) -> "VadSegmenter":
        """Load a private Silero model off-loop and return a ready segmenter."""
        detector = await asyncio.to_thread(SileroFrameDetector)
        return cls(detector, settings)

    async def feed(self, audio: Audio) -> List[Audio]:
        """Accept at most one second of 16 kHz PCM; return completed utterances."""
        events = await self.feed_events(audio)
        return [
            event.audio
            for event in events
            if isinstance(event, CallerInput) and event.audio is not None
        ]

    async def feed_events(self, audio: Audio) -> List[Union[SpeechStarted, CallerInput]]:
        """Return speech onset promptly and utterance chunks only at acoustic boundaries.

        A duration-limited chunk has continues=True; no reply should begin before
        the final chunk. This preserves the caller's turn during long speech.
        """
        if audio.sample_rate != 16000 or audio.duration_seconds > 1:
            raise ValueError("VAD packets must be 16 kHz PCM and at most one second")
        async with self._lock:
            if self._closed:
                raise RuntimeError("VAD segmenter is closed")
            # Shield and drain inference on cancellation before releasing the
            # lock; cancelling to_thread alone does not stop its native thread.
            inference = asyncio.create_task(asyncio.to_thread(self._feed, audio.pcm))
            cancelled = False
            while not inference.done():
                try:
                    await asyncio.shield(inference)
                except asyncio.CancelledError:
                    cancelled = True
            result = inference.result()
            if cancelled:
                raise asyncio.CancelledError
            return result

    def _feed(self, pcm: bytes) -> List[Union[SpeechStarted, CallerInput]]:
        self._pending.extend(pcm)
        output: List[Union[SpeechStarted, CallerInput]] = []
        while len(self._pending) >= 1024:
            frame = bytes(self._pending[:1024])
            del self._pending[:1024]
            self._utterance.extend(frame)
            if self._detector.probability(frame) >= self._settings.threshold:
                self._speech_frames += 1
                self._silence_frames = 0
            elif self._speech_frames or self._continuation:
                self._silence_frames += 1
            else:
                keep = max(1024, self._settings.pre_roll_ms * 32)
                del self._utterance[:-keep]
            if self._speech_frames * 32 >= self._settings.min_speech_ms and not self._started:
                self._started = True
                if not self._continuation:
                    output.append(SpeechStarted())
            ended = self._silence_frames * 32 >= self._settings.silence_ms
            full = len(self._utterance) >= self._settings.max_utterance_seconds * 32000
            if ended or full:
                if self._started or self._continuation:
                    output.append(
                        CallerInput(
                            audio=Audio(bytes(self._utterance)), continues=full and not ended
                        )
                    )
                self._reset(continuation=full and not ended)
        return output

    def _reset(self, continuation: bool = False) -> None:
        self._utterance.clear()
        self._speech_frames = 0
        self._silence_frames = 0
        self._detector.reset()
        self._started = False
        self._continuation = continuation

    async def flush(self) -> List[Audio]:
        """Finish the stream; return trailing speech once, dropping pure silence."""
        events = await self.finish_events()
        return [event.audio for event in events if event.audio is not None]

    async def finish_events(self) -> List[CallerInput]:
        """Flush a stream once, including an empty final marker after a hard chunk limit."""
        async with self._lock:
            if self._closed:
                return []
            self._closed = True
            output: List[CallerInput] = []
            if self._started or self._continuation:
                data = bytes(self._utterance + self._pending)
                output.append(CallerInput(audio=Audio(data)) if data else CallerInput(text=""))
            self._pending.clear()
            self._utterance.clear()
            return output
