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

    def test_the_language_flag_sets_the_opening_and_the_starting_prompt(self) -> None:
        from voice_agent.personas.models import AccountEvidence, CustomerProfile
        from voice_agent.personas.prompts_new import (
            ENGLISH_PROMPT,
            TAMIL_PROMPT,
            collections_prompt,
        )
        from voice_agent.personas.spoken import opening_line

        record = AccountEvidence(
            account_id="axis-loans-row-2",
            bank_name="Axis Bank",
            last_four="0839",
            customer=CustomerProfile(
                name="RAGHU G S", account_tail="0839", product="personal loan"
            ),
        )
        for flag, prompt, spoken in (
            ("en-IN", ENGLISH_PROMPT, "I'm Aditya, an AI assistant"),
            ("ta-IN", TAMIL_PROMPT, "நான் Aditya"),
        ):
            with self.subTest(flag=flag):
                language = parser().parse_args(["--language", flag]).language
                self.assertIn(spoken, opening_line(record, language))
                self.assertIs(collections_prompt(language), prompt)

    def test_the_voice_and_the_name_in_the_greeting_agree(self) -> None:
        # A male voice introducing itself by a female name, or the reverse, is the first
        # thing the caller hears. Both stacks default to the same pair.
        from voice_agent.config import Settings
        from voice_agent.personas.spoken import AGENT_NAME

        with patch.dict("os.environ", {}, clear=True):
            settings = Settings.from_env()
        self.assertEqual((settings.speaker, settings.agent_name), ("aditya", "Aditya"))
        self.assertEqual((Settings().speaker, AGENT_NAME), ("aditya", "Aditya"))
        # Sarvam speaker names are case-sensitive; the name as people type it still works.
        with patch.dict("os.environ", {"SARVAM_SPEAKER": " Aditya "}, clear=True):
            self.assertEqual(Settings.from_env().speaker, "aditya")
        livekit = Path("livekit/agent.py").read_text(encoding="utf-8")
        self.assertIn('os.getenv("SARVAM_SPEAKER", "aditya")', livekit)

    @unittest.skipUnless(
        Path("sample_data/Axis Cards  AL  PL.xlsx").exists(), "Local user workbook unavailable"
    )
    def test_sample_rows_retain_the_name_the_greeting_needs_and_nothing_more(self) -> None:
        store = load_axis_samples(Path("sample_data/Axis Cards  AL  PL.xlsx"), 3)
        self.assertEqual(len(store.records()), 6)
        for record in store.records():
            self.assertEqual(len(record.last_four), 4)
            self.assertEqual(record.payment_status.value, "unknown")
            self.assertIsNotNone(record.dpd)
            # The customer's name is imported, because the opening has to greet them
            # by it and ask whether it is really them.
            assert record.customer is not None
            self.assertTrue(record.customer.name)
            self.assertEqual(record.customer.account_tail, record.last_four)
            # Everything else the row knows about them stays in the workbook: the
            # imported record has no field that could carry it.
            dumped = record.model_dump()
            for leaked in ("address", "mobile", "phone", "employer", "organisation"):
                self.assertNotIn(leaked, dumped)
            self.assertNotIn(record.customer.name.upper(), record.source)

    def test_a_card_row_is_identified_by_the_card_the_customer_carries(self) -> None:
        # The internal account number ends 8405 and the card ends 4274. Only one of
        # those is a number the customer can check against something in their wallet.
        store = load_axis_samples(Path("sample_data/Axis Cards  AL  PL.xlsx"), 1)
        card = store.records()[0]
        self.assertEqual(card.account_id, "axis-cards-row-2")
        self.assertEqual(card.last_four, "4274")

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
