"""Call-time awareness: what the agent is told about now, and when it may call back."""

import json
import unittest
from datetime import date, datetime, timedelta
from typing import Any, Dict

from voice_agent.personas.actions import ActionGate
from voice_agent.personas.models import ToolCall
from voice_agent.personas.scheduling import (
    BUSINESS_END,
    BUSINESS_START,
    IST,
    clock,
    earliest_slot,
    is_working_day,
    next_working_day,
    parse_callback,
    spoken_day,
)
from voice_agent.shared.models import CallRequest, CallSession
from voice_agent.shared.numbers import spoken_time


def ist(text: str) -> datetime:
    """Build an IST instant from a naive ISO string, the way a caller's clock reads."""
    return datetime.fromisoformat(text).replace(tzinfo=IST)


# A fixed week the tests reason about: Friday the 4th through Monday the 7th of
# September 2026. Pinning it keeps every weekday assertion true forever.
FRIDAY = ist("2026-09-04T11:00")
SATURDAY = ist("2026-09-05T11:00")
SUNDAY = ist("2026-09-06T11:00")
MONDAY = ist("2026-09-07T11:00")


class WorkingDayTests(unittest.TestCase):
    def test_the_weekend_is_not_a_calling_day(self) -> None:
        self.assertTrue(is_working_day(FRIDAY.date()))
        self.assertFalse(is_working_day(SATURDAY.date()))
        self.assertFalse(is_working_day(SUNDAY.date()))
        self.assertTrue(is_working_day(MONDAY.date()))

    def test_the_next_working_day_skips_the_weekend_from_either_side(self) -> None:
        for day in (FRIDAY, SATURDAY, SUNDAY):
            with self.subTest(day=day.date().isoformat()):
                self.assertEqual(next_working_day(day.date()), MONDAY.date())
        self.assertEqual(next_working_day(MONDAY.date()), date(2026, 9, 8))

    def test_the_earliest_slot_respects_both_the_day_and_the_hour(self) -> None:
        # Mid-morning on a working day: right now is already callable.
        self.assertEqual(earliest_slot(FRIDAY), FRIDAY)
        # Before opening, the same day still works.
        self.assertEqual(
            earliest_slot(ist("2026-09-04T06:00")),
            datetime.combine(FRIDAY.date(), BUSINESS_START, IST),
        )
        # After closing on a Friday, and any time at the weekend, it is Monday morning.
        monday_open = datetime.combine(MONDAY.date(), BUSINESS_START, IST)
        self.assertEqual(earliest_slot(ist("2026-09-04T21:30")), monday_open)
        self.assertEqual(earliest_slot(SATURDAY), monday_open)
        self.assertEqual(earliest_slot(SUNDAY), monday_open)


class CallbackParsingTests(unittest.TestCase):
    def test_a_working_day_inside_hours_is_accepted_as_ist(self) -> None:
        when, reason = parse_callback("2026-09-07T15:30", now=FRIDAY)
        self.assertEqual(reason, "")
        assert when is not None
        self.assertEqual(when, ist("2026-09-07T15:30"))
        # A time with no zone is the customer's time, not the server's.
        self.assertEqual(when.utcoffset(), timedelta(hours=5, minutes=30))

    def test_a_saturday_or_sunday_is_refused_and_monday_offered(self) -> None:
        for requested in ("2026-09-05T11:00", "2026-09-06T11:00"):
            with self.subTest(requested=requested):
                when, reason = parse_callback(requested, now=FRIDAY)
                self.assertIsNone(when)
                self.assertIn("weekend", reason)
                self.assertIn("Monday, 7 September 2026", reason)
                self.assertIn("what time on that day", reason)

    def test_a_date_without_a_time_asks_for_the_preferred_time(self) -> None:
        when, reason = parse_callback("2026-09-07", now=FRIDAY)
        self.assertIsNone(when)
        self.assertIn("no time of day", reason)
        self.assertIn("what time on that day", reason)
        self.assertIn(BUSINESS_START.strftime("%H:%M"), reason)

    def test_an_hour_outside_the_calling_window_is_refused(self) -> None:
        for requested in ("2026-09-07T07:00", "2026-09-07T22:00"):
            with self.subTest(requested=requested):
                when, reason = parse_callback(requested, now=FRIDAY)
                self.assertIsNone(when)
                self.assertIn("outside calling hours", reason)
                self.assertIn(BUSINESS_END.strftime("%H:%M"), reason)

    def test_a_refusal_gives_the_words_for_every_time_it_names(self) -> None:
        _, reason = parse_callback("2026-09-07T07:00", now=FRIDAY)
        self.assertIn("07:00 (say: seven o'clock in the morning)", reason)
        self.assertIn("10:00 (say: ten o'clock in the morning)", reason)
        self.assertIn("19:00 (say: seven o'clock in the evening)", reason)

    def test_the_boundary_hours_are_open_at_the_start_and_shut_at_the_end(self) -> None:
        self.assertIsNotNone(parse_callback("2026-09-07T10:00", now=FRIDAY)[0])
        self.assertIsNone(parse_callback("2026-09-07T19:00", now=FRIDAY)[0])

    def test_a_time_already_gone_is_refused_with_a_real_alternative(self) -> None:
        when, reason = parse_callback("2026-09-04T09:00", now=FRIDAY)
        self.assertIsNone(when)
        self.assertIn("already passed", reason)
        self.assertIn("earliest we could call", reason)

    def test_vague_or_missing_answers_send_the_agent_back_to_the_customer(self) -> None:
        for value in (None, "", "   ", "sometime next week", 7):
            with self.subTest(value=value):
                when, reason = parse_callback(value, now=FRIDAY)
                self.assertIsNone(when)
                self.assertTrue(reason.startswith("Refused."))


class ClockPromptTests(unittest.TestCase):
    def test_the_block_states_the_date_the_weekday_and_the_hour(self) -> None:
        block = clock(MONDAY).describe()
        self.assertIn("Monday, 7 September 2026", block)
        self.assertIn("11:00", block)
        self.assertIn("Asia/Kolkata", block)

    def test_every_digit_date_and_time_carries_the_words_to_say_it(self) -> None:
        # The digits stay for the schedule_callback argument. Given only those, a live
        # call offered a window of "10.30" to "12.30" and the voice read two decimals.
        block = clock(MONDAY).describe()
        self.assertEqual(spoken_day(MONDAY.date()), "Monday, September seventh")
        self.assertIn("Monday, 7 September 2026 (say: Monday, September seventh)", block)
        self.assertIn("11:00 (say: eleven o'clock in the morning)", block)
        self.assertIn("(say: " + spoken_time(BUSINESS_START) + ")", block)
        self.assertIn("(say: seven o'clock in the evening)", block)
        self.assertIn("Never say the digits", block)

    def test_the_block_always_carries_the_weekend_rule_and_a_time_question(self) -> None:
        block = clock(MONDAY).describe()
        self.assertIn("Saturday and Sunday are never calling days", block)
        self.assertIn("what time of day suits them", block)
        self.assertIn(BUSINESS_START.strftime("%H:%M"), block)

    def test_a_weekend_call_is_told_today_is_not_a_calling_day(self) -> None:
        block = clock(SUNDAY).describe()
        self.assertIn("Today is Sunday, which is not a calling day", block)
        self.assertIn("The next one is Monday, 7 September 2026", block)
        self.assertFalse(clock(SUNDAY).is_working_day)

    def test_a_working_day_is_not_told_it_is_a_weekend(self) -> None:
        block = clock(MONDAY).describe()
        self.assertNotIn("is not a calling day", block)
        self.assertIn("next working day after today", block)

    def test_the_clock_converts_any_zone_to_the_customers(self) -> None:
        utc_midnight = datetime.fromisoformat("2026-09-07T00:00+00:00")
        # 00:00 UTC is already 05:30 on the 7th in India: the date the customer lives in.
        self.assertEqual(clock(utc_midnight).today, date(2026, 9, 7))
        self.assertEqual(clock(utc_midnight).weekday, "Monday")


class GatedCallbackTests(unittest.IsolatedAsyncioTestCase):
    """The window is enforced by the gate, not merely described to the model."""

    def setUp(self) -> None:
        self.session = CallSession(CallRequest("call", "sample", "Test policy"))
        self.gate = ActionGate(self.session)

    async def result(self, when: Any) -> Dict[str, Any]:
        payload: Dict[str, Any] = json.loads(
            await self.gate.execute(
                ToolCall("id-1", "schedule_callback", json.dumps({"when": when}))
            )
        )
        return payload

    @staticmethod
    def upcoming(offset_days: int = 3) -> date:
        """Return a working day comfortably in the future of the real clock."""
        day = clock().today + timedelta(days=offset_days)
        return day if is_working_day(day) else next_working_day(day)

    async def test_a_weekend_booking_cannot_be_made_even_if_the_model_asks(self) -> None:
        saturday = clock().today + timedelta(days=(5 - clock().today.weekday()) % 7 + 7)
        outcome = await self.result(saturday.isoformat() + "T11:00")
        self.assertFalse(outcome["ok"])
        self.assertIn("weekend", outcome["error"])
        self.assertFalse(self.session.conversation.tool_audit[0].allowed)

    async def test_a_working_day_booking_runs_and_is_audited(self) -> None:
        outcome = await self.result(self.upcoming().isoformat() + "T15:00")
        self.assertTrue(outcome["ok"])
        self.assertTrue(self.session.conversation.tool_audit[0].allowed)

    async def test_a_bare_date_is_refused_so_the_agent_asks_for_a_time(self) -> None:
        outcome = await self.result(self.upcoming().isoformat())
        self.assertFalse(outcome["ok"])
        self.assertIn("what time on that day", outcome["error"])
