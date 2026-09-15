"""Usage accounting: silence measurement, per-call totals, and the saved report."""

import json
import tempfile
import unittest
from pathlib import Path

from voice_agent.shared.audio import SILENCE_PEAK, peak_amplitude
from voice_agent.shared.usage import (
    CALL_COLUMNS,
    REPORT_TIMEZONE,
    CallUsage,
    UsageWriter,
    current_usage,
    load_records,
    render_report,
    track_call,
)


def _tone(samples: int, amplitude: int) -> bytes:
    return b"".join(int(amplitude).to_bytes(2, "little", signed=True) for _ in range(samples))


class UsageTests(unittest.TestCase):
    def test_peak_amplitude_separates_speech_from_a_silent_packet(self) -> None:
        self.assertEqual(peak_amplitude(b""), 0)
        self.assertLess(peak_amplitude(_tone(512, 5)), SILENCE_PEAK)
        self.assertGreaterEqual(peak_amplitude(_tone(512, 9000)), SILENCE_PEAK)
        # An odd trailing byte is dropped rather than raising on a partial sample.
        self.assertEqual(peak_amplitude(_tone(2, 1000) + b"\x00"), 1000)

    def test_context_variable_is_scoped_to_one_call(self) -> None:
        self.assertIsNone(current_usage())
        with track_call("call-1", "account-1", "case-1") as usage:
            self.assertIs(current_usage(), usage)
        self.assertIsNone(current_usage())

    def test_silence_share_counts_only_what_was_streamed(self) -> None:
        usage = CallUsage("call-2")
        for _ in range(10):
            usage.asr_packet(0.032, silent=True)
        for _ in range(10):
            usage.asr_packet(0.032, silent=False)
        self.assertAlmostEqual(usage.asr_stream_audio_seconds, 0.64, places=3)
        self.assertAlmostEqual(usage.asr_stream_silence_seconds, 0.32, places=3)
        self.assertAlmostEqual(usage.asr_speech_seconds, 0.32, places=3)
        self.assertAlmostEqual(usage.asr_silence_share, 0.5, places=6)
        self.assertEqual(usage.asr_stream_packets, 20)
        # Packets are aggregated, never one event each: a call streams thousands.
        self.assertEqual(usage.events, [])

    def test_reported_tokens_are_used_and_absence_is_stated_not_estimated(self) -> None:
        usage = CallUsage("call-3")
        usage.llm_request("sarvam-105b-conversations", 6000, 120, 1.5, 0.4)
        self.assertFalse(usage.llm_tokens_measured)
        self.assertEqual(usage.summary()["llm_tokens_source"], "not_reported")
        self.assertEqual(usage.llm_total_tokens, 0)
        usage.llm_request("sarvam-105b-conversations", 6100, 90, 1.2, 0.3, 1500, 40, 1540)
        self.assertTrue(usage.llm_tokens_measured)
        self.assertEqual(usage.llm_total_tokens, 1540)
        self.assertEqual(usage.llm_requests, 2)
        self.assertEqual(usage.llm_prompt_chars, 12100)
        # First-token latency is the first one seen, not the last.
        self.assertAlmostEqual(usage.llm_first_delta_seconds, 0.4, places=6)

    def test_finish_is_idempotent_and_stamps_a_duration(self) -> None:
        usage = CallUsage("call-4")
        usage.finish("completed", "conversation_completed")
        first = usage.ended_at
        usage.finish("failed", "call_failed")
        self.assertEqual(usage.ended_at, first)
        self.assertEqual(usage.status, "completed")
        self.assertGreaterEqual(usage.duration_seconds, 0.0)

    def test_written_record_carries_day_time_and_seconds_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            usage = CallUsage("call-5", "axis-cards-row-2", "case-9")
            usage.turn("caller", 3.25, language="ta-IN")
            usage.tts_segment("bulbul:v3", 84, 5.5, 0.9, streaming=True)
            usage.tool("send_payment_link", allowed=True)
            usage.finish("completed", "promise_recorded")
            UsageWriter(Path(directory)).write(usage)

            day = usage.started_at.astimezone(REPORT_TIMEZONE).strftime("%Y-%m-%d")
            calls = (Path(directory) / ("calls-" + day + ".csv")).read_text().splitlines()
            self.assertEqual(
                calls[0].split(",")[:5],
                ["day", "weekday", "start_time", "end_time", "seconds"],
            )
            self.assertEqual(len(calls), 2)
            events = (Path(directory) / ("events-" + day + ".csv")).read_text().splitlines()
            self.assertEqual(events[0].split(",")[:4], ["day", "time", "seconds", "offset_seconds"])
            self.assertEqual(len(events), 4)

            records = load_records(Path(directory))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["call_id"], "call-5")
            self.assertEqual(records[0]["case_id"], "case-9")
            self.assertEqual(records[0]["tts_characters"], 84)
            self.assertEqual(records[0]["turns"], 1)
            self.assertEqual(records[0]["tool_calls"], 1)
            self.assertIn("call-5"[:12], render_report(records))

            # A second call on the same day appends rather than replacing the header.
            second = CallUsage("call-6", "axis-cards-row-3")
            second.finish("failed", "call_failed", "ProviderError")
            UsageWriter(Path(directory)).write(second)
            calls = (Path(directory) / ("calls-" + day + ".csv")).read_text().splitlines()
            self.assertEqual(len(calls), 3)
            self.assertEqual(len(load_records(Path(directory))), 2)

    def test_report_is_readable_without_any_records(self) -> None:
        self.assertEqual(render_report([]), "No usage records found.")

    def test_events_serialize_without_customer_content(self) -> None:
        usage = CallUsage("call-7")
        usage.turn("caller", 2.0, language="ta-IN", persona="hardship_support")
        payload = json.dumps(usage.record_json())
        self.assertIn("hardship_support", payload)
        self.assertNotIn("content", payload)


if __name__ == "__main__":
    unittest.main()


class CacheAccountingTests(unittest.TestCase):
    def test_cached_prompt_tokens_are_priced_at_the_cached_rate(self) -> None:
        usage = CallUsage("call-8")
        # One turn: 5,000 prompt tokens of which 4,400 were a reused prefix.
        usage.llm_request("sarvam-105b", 20000, 150, 1.1, 0.3, 5000, 40, 5040, 4400)
        self.assertEqual(usage.llm_cached_prompt_tokens, 4400)
        self.assertAlmostEqual(usage.llm_cache_hit_share, 0.88, places=6)
        expected = (600 * 29.28 + 4400 * 10.98 + 40 * 73.2) / 1_000_000
        self.assertAlmostEqual(usage.llm_rupees, expected, places=9)
        uncached = (5000 * 29.28 + 40 * 73.2) / 1_000_000
        self.assertAlmostEqual(usage.llm_rupees_uncached, uncached, places=9)
        self.assertGreater(usage.llm_rupees_uncached, usage.llm_rupees)

    def test_a_provider_that_reports_no_cache_field_is_not_read_as_a_miss(self) -> None:
        usage = CallUsage("call-9")
        usage.llm_request("sarvam-105b", 20000, 150, 1.1, 0.3, 5000, 40, 5040, None)
        self.assertEqual(usage.llm_cached_prompt_tokens, 0)
        self.assertEqual(usage.llm_cache_hit_share, 0.0)
        # With nothing cached the two prices agree, so no saving is claimed.
        self.assertAlmostEqual(usage.llm_rupees, usage.llm_rupees_uncached, places=9)

    def test_summary_carries_the_cache_and_cost_columns(self) -> None:
        usage = CallUsage("call-10")
        usage.llm_request("sarvam-105b", 20000, 150, 1.1, 0.3, 5000, 40, 5040, 4400)
        summary = usage.summary()
        self.assertEqual(summary["llm_cached_prompt_tokens"], 4400)
        self.assertEqual(summary["llm_cache_hit_pct"], 88.0)
        self.assertGreater(summary["llm_rupees_saved_by_cache"], 0)
        self.assertIn("llm_rupees", CALL_COLUMNS)
        self.assertIn("llm_cache_hit_pct", CALL_COLUMNS)


class LedgerAdoptionTests(unittest.TestCase):
    """A live call recorded zero ASR seconds because its capture pump started early.

    The microphone transport opens its socket and starts streaming before the call is
    admitted. A task copies the context when it is created, so that pump ran outside
    the ledger the manager opened afterwards and every packet went unrecorded.
    """

    def test_a_ledger_already_open_for_this_call_is_adopted(self) -> None:
        with track_call("call-11", "account", "case") as outer:
            outer.asr_packet(0.032, silent=False)
            with track_call("call-11", "account", "case") as inner:
                self.assertIs(inner, outer)
                inner.asr_packet(0.032, silent=True)
            # Still current after the inner block: adopting must not reset it.
            self.assertIs(current_usage(), outer)
        self.assertEqual(outer.asr_stream_packets, 2)
        self.assertAlmostEqual(outer.asr_stream_silence_seconds, 0.032, places=6)

    def test_a_different_call_never_adopts_another_call_ledger(self) -> None:
        with track_call("call-12") as outer:
            with track_call("call-13") as inner:
                self.assertIsNot(inner, outer)
                inner.asr_packet(0.032, silent=False)
            self.assertIs(current_usage(), outer)
        self.assertEqual(outer.asr_stream_packets, 0)

    def test_work_started_before_the_ledger_records_nothing(self) -> None:
        # The shape of the original defect, stated so it cannot come back silently.
        self.assertIsNone(current_usage())
        with track_call("call-14") as usage:
            self.assertIs(current_usage(), usage)
        self.assertIsNone(current_usage())
