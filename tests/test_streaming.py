"""Shared stream framing and audio conversion behavior."""

import unittest
from typing import AsyncIterator

from voice_agent.shared.audio import from_wav, to_wav
from voice_agent.shared.models import Audio
from voice_agent.shared.streaming import SentenceBuffer, sse_data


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
