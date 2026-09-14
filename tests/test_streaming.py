"""Shared stream framing, audio conversion, and what is worth sending to a meter."""

import struct
import unittest
from typing import AsyncIterator, List

from voice_agent.config import Settings
from voice_agent.shared.audio import SilenceGate, from_wav, to_wav
from voice_agent.shared.models import Audio
from voice_agent.shared.streaming import SentenceBuffer, sse_data


def packet(level: int, milliseconds: int = 32) -> Audio:
    """Return one capture packet held at a constant amplitude."""
    samples = int(16000 * milliseconds / 1000)
    return Audio(struct.pack("<%dh" % samples, *([level] * samples)))


def run(gate: SilenceGate, packets: List[Audio]) -> tuple:
    """Feed a whole stream; return the seconds sent and the seconds withheld."""
    sent = withheld = 0.0
    for item in packets:
        released, dropped = gate.push(item)
        sent += sum(part.duration_seconds for part in released)
        withheld += dropped
    return round(sent, 3), round(withheld, 3)


class StreamingTests(unittest.IsolatedAsyncioTestCase):
    async def test_multiline_sse_and_comments(self) -> None:
        async def lines() -> AsyncIterator[str]:
            for line in [
                ": heartbeat",
                "event: message",
                "data: one",
                "data: two",
                "",
                "data: incomplete",
            ]:
                yield line

        self.assertEqual([event async for event in sse_data(lines())], ["one\ntwo"])

    async def test_oversize_event_rejected(self) -> None:
        async def lines() -> AsyncIterator[str]:
            yield "data: too long"
            yield ""

        with self.assertRaises(ValueError):
            _ = [event async for event in sse_data(lines(), 3)]

    def test_a_short_reply_stays_one_segment_so_it_is_spoken_as_one_breath(self) -> None:
        # Two sentences split at the full stop are two synthesis requests, two
        # playbacks and a round trip of silence between them, which is what a
        # recorded greeting sounded like. Below the floor, the buffer keeps them.
        buffer = SentenceBuffer(min_chars=200)
        self.assertEqual(buffer.push("Hi Raghu. I am calling about your card. Is that you?"), [])
        self.assertEqual(
            buffer.flush(), "Hi Raghu. I am calling about your card. Is that you?"
        )

    def test_a_long_reply_still_splits_at_the_first_boundary_past_the_floor(self) -> None:
        buffer = SentenceBuffer(min_chars=40)
        segments = buffer.push("One. Two. " + "Three is a longer sentence here. " * 3)
        self.assertTrue(segments)
        self.assertTrue(all(len(segment) >= 40 for segment in segments))
        self.assertTrue(segments[0].startswith("One. Two."))

    def test_the_floor_may_not_exceed_the_segment_bound(self) -> None:
        with self.assertRaises(ValueError):
            SentenceBuffer(max_chars=100, min_chars=200)

    def test_sentence_boundaries_keep_decimal_numbers_and_flush_tail(self) -> None:
        buffer = SentenceBuffer()
        self.assertEqual(buffer.push("Amount 12."), [])
        self.assertEqual(buffer.push("50. Next"), ["Amount 12.50."])
        self.assertEqual(buffer.flush(), "Next")
        self.assertEqual(buffer.flush(), "")

    def test_unpunctuated_text_remains_bounded(self) -> None:
        buffer = SentenceBuffer(max_chars=16)
        parts = buffer.push("x" * 100)
        parts.append(buffer.flush())
        self.assertTrue(all(len(part) <= 16 for part in parts))
        self.assertEqual("".join(parts), "x" * 100)

    def test_pcm_wav_round_trip(self) -> None:
        audio = Audio(b"\x00\x01" * 1024)
        self.assertEqual(from_wav(to_wav(audio)), audio)

    def test_abbreviations_quotes_and_tamil_boundaries(self) -> None:
        buffer = SentenceBuffer()
        self.assertEqual(
            buffer.push('Dr. Rao said "Rs. 500.25 is due." Next'),
            ['Dr. Rao said "Rs. 500.25 is due."'],
        )
        self.assertEqual(buffer.flush(), "Next")
        self.assertEqual(buffer.push("நன்றி. எப்படி செலுத்தினீர்கள்? "), ["நன்றி.", "எப்படி செலுத்தினீர்கள்?"])


class SilenceGateTests(unittest.TestCase):
    """A 177-second call streamed 177 seconds to a meter, 64% of it silence."""

    SPEECH = 6000
    QUIET = 20

    def test_a_call_of_pure_silence_costs_almost_nothing(self) -> None:
        sent, withheld = run(SilenceGate(0.8, 0.32), [packet(self.QUIET) for _ in range(300)])
        self.assertEqual(sent, 0.0)
        # Everything but the pre-roll still held for a caller who may yet speak.
        self.assertAlmostEqual(withheld, 300 * 0.032 - 0.32, places=2)

    def test_speech_carries_its_pre_roll_and_its_endpointing_silence_with_it(self) -> None:
        stream = (
            [packet(self.QUIET)] * 60 + [packet(self.SPEECH)] * 10 + [packet(self.QUIET)] * 60
        )
        sent, withheld = run(SilenceGate(0.8, 0.32), stream)
        # 0.32s of pre-roll, 0.32s of speech, and the 0.8s hangover Sarvam needs to
        # hear before it will finalize the transcript.
        self.assertEqual(sent, 1.44)
        self.assertEqual(sent + withheld + 0.32, round(sum(p.duration_seconds for p in stream), 3))

    def test_the_first_syllable_is_never_clipped(self) -> None:
        gate = SilenceGate(0.8, 0.32)
        for _ in range(30):
            gate.push(packet(self.QUIET))
        released, _ = gate.push(packet(self.SPEECH))
        # The onset packet plus a full pre-roll ahead of it.
        self.assertEqual(round(sum(part.duration_seconds for part in released), 3), 0.352)

    def test_continuous_speech_is_never_held_back(self) -> None:
        stream = [packet(self.SPEECH) for _ in range(50)]
        self.assertEqual(run(SilenceGate(0.8, 0.32), stream), (1.6, 0.0))

    def test_a_zero_hangover_streams_everything_exactly_as_before(self) -> None:
        gate = SilenceGate(hangover_seconds=0)
        self.assertFalse(gate.enabled)
        self.assertEqual(run(gate, [packet(self.QUIET) for _ in range(50)]), (1.6, 0.0))

    def test_the_windows_must_be_real_durations(self) -> None:
        with self.assertRaises(ValueError):
            SilenceGate(-1, 0.32)
        with self.assertRaises(ValueError):
            SilenceGate(0.8, 0.32, threshold=0)

    def test_settings_refuse_a_gate_that_would_swallow_the_endpointing_silence(self) -> None:
        # Shorter than the trailing silence Sarvam needs and the caller's turn never
        # completes, which is a broken call rather than a cheaper one.
        with self.assertRaises(ValueError):
            Settings(asr_silence_ms=300, asr_gate_hangover_ms=300)
        self.assertEqual(Settings(asr_gate_hangover_ms=0).asr_gate_hangover_ms, 0)
        self.assertGreater(Settings().asr_gate_hangover_ms, Settings().asr_silence_ms)
