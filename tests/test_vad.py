"""VAD boundaries are tested without downloading or initializing a model."""

import unittest

from voice_agent.shared.models import Audio, CallerInput, SpeechStarted
from voice_agent.transports.vad import VadSegmenter, VadSettings


class SampleDetector:
    def __init__(self) -> None:
        self.resets = 0

    def probability(self, frame: bytes) -> float:
        return 1.0 if frame[0] else 0.0

    def reset(self) -> None:
        self.resets += 1


class VadTests(unittest.IsolatedAsyncioTestCase):
    async def test_onset_precedes_final_transcript_and_long_chunks_end_on_silence(self) -> None:
        segmenter = VadSegmenter(
            SampleDetector(), VadSettings(min_speech_ms=32, silence_ms=32, max_utterance_seconds=1)
        )
        first = await segmenter.feed_events(Audio(b"\x01\x00" * 512))
        self.assertTrue(any(isinstance(event, SpeechStarted) for event in first))
        events = []
        for _ in range(31):
            events.extend(await segmenter.feed_events(Audio(b"\x01\x00" * 512)))
        self.assertTrue(any(isinstance(event, CallerInput) and event.continues for event in events))
        final = await segmenter.feed_events(Audio(bytes(1024)))
        self.assertTrue(
            any(isinstance(event, CallerInput) and not event.continues for event in final)
        )

    async def test_packet_boundaries_and_two_utterances(self) -> None:
        detector = SampleDetector()
        segmenter = VadSegmenter(detector, VadSettings(min_speech_ms=32, silence_ms=32))
        speech, silence = b"\x01\x00" * 512, b"\x00\x00" * 512
        self.assertEqual(await segmenter.feed(Audio(speech[:500])), [])
        first = await segmenter.feed(Audio(speech[500:] + silence))
        second = await segmenter.feed(Audio(speech + silence))
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)
        self.assertEqual(detector.resets, 2)

    async def test_silence_is_not_an_utterance_and_flush_is_idempotent(self) -> None:
        segmenter = VadSegmenter(SampleDetector())
        for _ in range(20):
            self.assertEqual(await segmenter.feed(Audio(b"\0\0" * 16000)), [])
        self.assertEqual(await segmenter.flush(), [])
        self.assertEqual(await segmenter.flush(), [])

    async def test_trailing_speech_and_rate_validation(self) -> None:
        segmenter = VadSegmenter(SampleDetector(), VadSettings(min_speech_ms=32))
        with self.assertRaises(ValueError):
            await segmenter.feed(Audio(b"\0\0", 8000))
        await segmenter.feed(Audio(b"\x01\x00" * 512))
        self.assertEqual(len(await segmenter.flush()), 1)

    async def test_long_speech_is_split_below_asr_limit(self) -> None:
        segmenter = VadSegmenter(
            SampleDetector(), VadSettings(min_speech_ms=32, max_utterance_seconds=1)
        )
        output = []
        for _ in range(4):
            output.extend(await segmenter.feed(Audio(b"\x01\x00" * 16000)))
        self.assertGreaterEqual(len(output), 3)
        self.assertTrue(all(chunk.duration_seconds < 30 for chunk in output))
