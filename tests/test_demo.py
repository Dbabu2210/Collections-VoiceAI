"""Offline checks for microphone buffering, consent, and masked workbook evidence."""

import unittest
from pathlib import Path
from unittest.mock import patch

from tools.demo.__main__ import main, parser
from tools.demo.audio_device import PlaybackBuffer
from tools.demo.evidence import load_axis_samples


class DemoTests(unittest.TestCase):
    def test_tamil_is_default(self) -> None:
        self.assertEqual(parser().parse_args([]).language, "ta-IN")

    def test_playback_clear_invalidates_old_writes(self) -> None:
        buffer = PlaybackBuffer(8)
        old = buffer.generation
        self.assertTrue(buffer.write(b"12345678", old))
        self.assertFalse(buffer.write(b"90", old))
        buffer.clear()
        self.assertFalse(buffer.write(b"stale", old))
        self.assertEqual(buffer.read(8), b"\0" * 8)
        self.assertTrue(buffer.write(b"new", buffer.generation))
        self.assertEqual(buffer.read(4), b"new\0")

    def test_echo_guard_covers_playback_and_survives_an_interrupt(self) -> None:
        buffer = PlaybackBuffer(8)
        self.assertFalse(buffer.sounded_within(10))
        buffer.write(b"ab", buffer.generation)
        buffer.read(2)
        self.assertTrue(buffer.sounded_within(10))
        # The frame already handed to the hardware is still audible after a barge-in.
        buffer.clear()
        self.assertTrue(buffer.sounded_within(10))
        self.assertFalse(buffer.sounded_within(0))

    def test_silence_read_does_not_hold_the_echo_guard_open(self) -> None:
        buffer = PlaybackBuffer(8)
        self.assertEqual(buffer.read(4), b"\0" * 4)
        self.assertFalse(buffer.sounded_within(10))

    def test_echo_guard_is_on_by_default(self) -> None:
        self.assertEqual(parser().parse_args([]).echo_guard_ms, 250)

    @unittest.skipUnless(
        Path("sample_data/Axis Cards  AL  PL.xlsx").exists(), "Local user workbook unavailable"
    )
    def test_sample_rows_retain_only_masked_evidence_and_historical_status(self) -> None:
        store = load_axis_samples(Path("sample_data/Axis Cards  AL  PL.xlsx"), 3)
        self.assertEqual(len(store.records()), 6)
        for record in store.records():
            self.assertEqual(len(record.last_four), 4)
            self.assertEqual(record.payment_status.value, "unknown")
            self.assertNotIn("name", record.model_dump())
            self.assertIsNotNone(record.dpd)

    def test_declined_consent_never_enters_runtime_or_microphone(self) -> None:
        from voice_agent.personas.evidence import LocalEvidenceStore
        from voice_agent.personas.models import AccountEvidence

        evidence = LocalEvidenceStore(
            {"axis-cards-row-2": AccountEvidence(account_id="axis-cards-row-2")}
        )
        with (
            patch("sys.argv", ["demo"]),
            patch("tools.demo.__main__.load_evidence", return_value=evidence),
            patch.dict("os.environ", {"SARVAM_API_KEY": "test"}),
            patch("builtins.input", return_value="no"),
            patch("tools.demo.__main__.AgentRuntime") as runtime,
            patch("tools.demo.__main__.MicrophoneTransport.open") as microphone,
        ):
            main()
            runtime.assert_not_called()
            microphone.assert_not_called()
