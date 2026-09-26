"""Callbacks booked from what the customer said, read back, and confirmed.

Two recorded calls got this wrong, and neither booked anything.
`output/demo/86616ff05c404aa99929b4824c777596.json`: the customer's wife was asked when
he could be reached, answered, and the call hung up on its own question about the time.
`output/demo/0ccd274803ce418a8f382f730c1af0a4.json`: "ஒரு 10 நாள் கழிச்சு கூப்பிடுங்க" was
answered with the next working day and a weekend excuse about a Tuesday.
"""

import json
import unittest
from datetime import date, datetime, time
from decimal import Decimal
from unittest import mock

from voice_agent.personas import service as service_module
from voice_agent.personas.actions import ActionGate
from voice_agent.personas.assessment import (
    LocalTurnAnalyzer,
    affirms,
    local_signals,
    mentions_a_call,
)
from voice_agent.personas.callbacks import ask, read_slot, wants_to_talk_now
from voice_agent.personas.evidence import LocalEvidenceStore
from voice_agent.personas.models import (
    AccountEvidence,
    ConversationState,
    CustomerProfile,
    Guidance,
    ToolCall,
    Topic,
)
from voice_agent.personas.scheduling import IST, clock
from voice_agent.personas.service import PersonaService
from voice_agent.personas.spoken import (
    CALLBACK_ASK,
    CALLBACK_NOTED,
    CALLBACK_UNBOOKED,
    CIBIL_REMINDER,
    HOLDER_ASK,
    HOLDER_WHEN,
    holder_line,
    opening_line,
)
from voice_agent.shared.models import (
    CallOutcome,
    CallRequest,
    CallSession,
    CallStatus,
    Message,
    Role,
)
from voice_agent.shared.pronunciation import for_speech
from voice_agent.storage.serialization import decode_outcome, encode_outcome

# When both recorded calls were made: Monday 14 September 2026, 09:42 in India.
MONDAY = datetime(2026, 9, 14, 9, 42, tzinfo=IST)

ACCOUNT = AccountEvidence(
    account_id="sample",
    bank_name="Axis Bank",
    last_four="4274",
    customer=CustomerProfile(
        name="SHANKAR DAYAL  DEEPAK", account_tail="4274", product="credit card"
    ),
    dpd=6600,
    outstanding_amount=Decimal("227877.03"),
    principal_amount=Decimal("98688"),
    source="test fixture",
)


class Call:
    """One call on the recorded account, with the clock pinned and every line heard."""

    def __init__(self, language: str = "ta-IN", now: datetime = MONDAY) -> None:
        self.service = PersonaService(LocalTurnAnalyzer(), LocalEvidenceStore({"sample": ACCOUNT}))
        self.session = CallSession(CallRequest("call", "sample", "Test policy", language=language))
        self.session.messages.append(Message(Role.ASSISTANT, opening_line(ACCOUNT, language)))
        self.now = now

    @property
    def state(self) -> ConversationState:
        return self.session.conversation

    async def say(self, text: str, heard: bool = True) -> Guidance:
        self.session.messages.append(Message(Role.USER, text))
        with mock.patch.object(service_module, "clock", lambda now=None: clock(self.now)):
            guidance = await self.service.guide(self.session)
        if heard:
            # What the orchestrator stores: each line as spoken, after its pronunciation fixes.
            for line in (guidance.spoken_override or "acknowledged", guidance.then_note):
                if line:
                    self.session.messages.append(
                        Message(Role.ASSISTANT, for_speech(line, self.session.language))
                    )
        return guidance

    @classmethod
    def arranging(cls, language: str = "ta-IN") -> "Call":
        """Return a call that has just asked the customer when a colleague may call."""
        call = cls(language)
        call.session.messages.append(Message(Role.USER, "ஆமா" if language == "ta-IN" else "Yes"))
        call.state.identity_confirmed = True
        line = ask(call.state, language)
        call.session.messages.append(Message(Role.ASSISTANT, for_speech(line, language)))
        return call


class ReadingASlotTests(unittest.TestCase):
    def test_the_phrases_callers_actually_used(self) -> None:
        cases = {
            "நீங்க கூப்பிடுங்க சார் ஒரு 10 நாள் கழிச்சு கூப்பிடுங்க சார்.": (date(2026, 9, 24), None),
            # Tomorrow, and two hours from now is not a time on tomorrow.
            "1 நாளைக்கு 2 hours-ல call பண்றீங்களா?": (date(2026, 9, 15), None),
            # Monday on a Monday is next Monday.
            "12:30 மாதிரி Monday": (date(2026, 9, 21), time(12, 30)),
            "week day-ல 12:30-க்கு": (None, time(12, 30)),
            "Maybe 10 AM": (None, time(10, 0)),
            "நாளைக்கு சாயங்காலம் 5 மணிக்கு": (date(2026, 9, 15), time(17, 0)),
            "call me on Friday evening": (date(2026, 9, 18), time(17, 0)),
            "அடுத்த வாரம் திங்கள் காலைல": (date(2026, 9, 21), time(11, 0)),
            "on the 24th at 11": (date(2026, 9, 24), time(11, 0)),
            "Call after six in the evening": (None, time(18, 0)),
            "in 2 hours": (date(2026, 9, 14), time(12, 0)),
            "10.5 12": (None, None),
            "Later, not today": (None, None),
            "நாளைக்கு முடியாது, Monday call பண்ணுங்க": (date(2026, 9, 21), None),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                slot = read_slot(text, MONDAY)
                self.assertEqual((slot.day, slot.time), expected)

    def test_a_count_of_days_is_not_a_question_about_the_remainder(self) -> None:
        self.assertNotIn(
            Topic.REMAINDER_QUERY, local_signals("ஒரு 10 நாள் கழிச்சு கூப்பிடுங்க").topics
        )
        self.assertIn(
            Topic.REMAINDER_QUERY, local_signals("interest கழிச்சா எவ்வளவு இருக்கும்?").topics
        )

    def test_a_weekday_is_a_payment_date_too(self) -> None:
        self.assertEqual(
            local_signals("I'll pay on Friday", MONDAY.date()).proposed_date, date(2026, 9, 18)
        )

    def test_hours_are_never_a_date_and_a_date_is_never_in_the_past(self) -> None:
        # `output/demo/4f4ab25880ce458099b96ba1256748ce.json` read "1-2" as the first of
        # February, a Sunday seven months gone.
        cases = {
            "1-2 மணி நேரம் கழிச்சு call பண்ண முடியுமா?": (date(2026, 9, 14), time(12, 0)),
            "call me on September 18 at 4 pm": (date(2026, 9, 18), time(16, 0)),
            "18th September காலைல": (date(2026, 9, 18), time(11, 0)),
            "செப்டம்பர் 21 சாயங்காலம்": (date(2026, 9, 21), time(17, 0)),
            "இல்ல இன்னைக்கு தேதி வந்து September 10": (None, None),
            "1/2 call பண்ணுங்க": (None, None),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                slot = read_slot(text, MONDAY)
                self.assertEqual((slot.day, slot.time), expected)

    def test_agreeing_with_the_verb_is_a_yes_and_asking_back_is_not(self) -> None:
        self.assertTrue(affirms("பண்ணலாம்."))
        self.assertTrue(affirms("பண்ணலாம் சார்."))
        self.assertFalse(affirms("பண்ணலாமா?"))

    def test_wanting_to_talk_now_is_told_apart_from_not_being_able_to(self) -> None:
        for said in (
            "No, no, you can talk to me. I am I am the person that you are referring to.",
            "I don't want a call back. You can talk to me right now.",
            "இப்பவே பேசுங்க",
            "சொல்லுங்க சொல்லுங்க sir",
            "Sollunga sollunga",
        ):
            with self.subTest(said=said):
                self.assertTrue(wants_to_talk_now(said))
        for said in ("I can't talk right now", "இப்ப பேச முடியாது", "நீங்களே சொல்லுங்க", "don't call me again"):
            with self.subTest(said=said):
                self.assertFalse(wants_to_talk_now(said))

    def test_a_count_of_months_is_a_date_and_a_month_gone_by_is_not(self) -> None:
        cases = {
            "1 month ஆகும்": (date(2026, 10, 14), 1),
            "ஒரு மாசம் கழிச்சு கட்டுறேன்": (date(2026, 10, 14), 1),
            "in a month": (date(2026, 10, 14), 1),
            "two months-ல கட்டுறேன்": (date(2026, 11, 14), 2),
            "about four months past due": (None, None),
            "next month": (None, None),
            "அடுத்த மாசம்": (None, None),
            "3 months ago": (None, None),
            "ரெண்டு மாசம் ஆச்சு": (None, None),
            "3 மாசமா கட்டல": (None, None),
            "once a month": (None, None),
        }
        for text, (due, count) in cases.items():
            with self.subTest(text=text):
                signals = local_signals(text, MONDAY.date())
                self.assertEqual((signals.proposed_date, signals.date_span_count), (due, count))

    def test_calls_already_made_are_not_a_question_or_a_request_to_be_called(self) -> None:
        complaint = "call பண்ணி call பண்ணி பேசிட்டு இருக்காங்க"
        self.assertFalse(mentions_a_call(complaint))
        self.assertNotIn(Topic.CUSTOMER_QUESTION, local_signals(complaint).topics)
        self.assertTrue(mentions_a_call("நாளைக்கு call பண்ணுங்க"))
        self.assertIn(Topic.CUSTOMER_QUESTION, local_signals("அவர் இருக்காரா").topics)


class RecordedCallTests(unittest.IsolatedAsyncioTestCase):
    async def test_ten_days_from_now_is_booked_on_the_twenty_fourth(self) -> None:
        call = Call("ta-IN")
        await call.say("ஆமா sir சொல்லுங்க sir")
        await call.say("நான் இப்போ கட்ட முடியாது")
        asked = await call.say("கஷ்டம் sir, கட்ட முடியாது")
        self.assertEqual(asked.spoken_override, CALLBACK_ASK["ta-IN"].format(whom="உங்கள"))
        times = await call.say("நீங்க கூப்பிடுங்க சார் ஒரு 10 நாள் கழிச்சு கூப்பிடுங்க சார்.")
        self.assertFalse(times.terminal)
        assert times.spoken_override is not None
        self.assertIn("Thursday, September twenty-fourth", times.spoken_override)
        self.assertNotIn("fifteenth", times.spoken_override)
        self.assertIsNone(call.state.proposed_date, "A callback day is never a payment date")
        # The evening of the two times offered: booked as they said it, never asked back.
        booked = await call.say("சாயங்காலம்")
        self.assertTrue(booked.terminal)
        self.assertEqual(booked.spoken_override, CALLBACK_NOTED["ta-IN"])
        self.assertEqual(
            booked.then_note,
            "Thursday, September twenty-fourth, சாயங்காலம் five o'clock-க்கு எங்க சக ஊழியர் "
            "உங்கள call பண்ணுவாங்க. நன்றி!",
        )
        self.assertEqual(call.state.callback_booked, datetime(2026, 9, 24, 17, 0, tzinfo=IST))
        self.assertEqual(call.state.disposition, "callback_scheduled")
        audit = call.state.tool_audit[-1]
        self.assertEqual((audit.tool, audit.allowed), ("schedule_callback", True))
        self.assertEqual(json.loads(audit.detail)["when"], "2026-09-24T17:00:00+05:30")

    async def test_the_wife_is_asked_what_time_and_the_call_waits_for_her(self) -> None:
        call = Call("ta-IN")
        asked = await call.say("இல்ல sir நான் உங்க wife பேசறேன்")
        self.assertEqual(asked.spoken_override, holder_line(HOLDER_ASK, "Shankar", "ta-IN"))
        when = await call.say("இல்ல sir அவரு வெளில போயிருக்காரு sir sorry")
        self.assertEqual(when.spoken_override, holder_line(HOLDER_WHEN, "Shankar", "ta-IN"))
        times = await call.say("1 நாளைக்கு 2 hours-ல call பண்றீங்களா?")
        self.assertFalse(times.terminal, "The recorded call hung up here, on its own question")
        self.assertEqual(
            times.spoken_override,
            "சரி. நாளைக்கு, Tuesday, September fifteenth அன்னைக்கு Shankar-அ காலைல eleven o'clock-ஆ, "
            "இல்ல சாயங்காலம் five o'clock-ஆ, எப்போ call பண்ணலாம்?",
        )
        booked = await call.say("காலைல")
        self.assertTrue(booked.terminal)
        self.assertIn("காலைல eleven o'clock-க்கு", booked.then_note or "")
        self.assertEqual(call.state.callback_booked, datetime(2026, 9, 15, 11, 0, tzinfo=IST))
        self.assertIn("Shankar-அ", booked.then_note or "")
        self.assertEqual(call.state.disposition, "callback_scheduled")

    async def test_the_wife_asks_for_a_call_in_an_hour_or_two_and_it_is_booked(self) -> None:
        """`output/demo/4f4ab25880ce458099b96ba1256748ce.json`, at the minute it was made.

        "1-2 மணி நேரம்" was read as the first of February, she was told nobody calls on a
        Sunday, and her "பண்ணலாம்" was heard as neither yes nor no, twice. Seven in the
        morning in India, so ten o'clock is today, and the line says so.
        """
        call = Call("ta-IN", datetime(2026, 9, 15, 7, 5, tzinfo=IST))
        await call.say("இல்ல நான் அவங்க wife பேசுறேன்")
        await call.say("அவர் இல்லை sir அவர் வெளியில் போயிருக்காரு கொஞ்சம்")
        offer = await call.say("1-2 மணி நேரம் கழிச்சு call பண்ண முடியுமா?")
        assert offer.spoken_override is not None
        self.assertNotIn("February", offer.spoken_override)
        self.assertNotIn("Sunday", offer.spoken_override)
        self.assertEqual(
            offer.spoken_override,
            "காலைல ten o'clock-ல இருந்து சாயங்காலம் seven o'clock வரைக்கும் தான் call பண்ணுவோம். "
            "இன்னைக்கு, Tuesday, September fifteenth, காலைல ten o'clock-க்கு Shankar-அ call பண்ணலாமா?",
        )
        booked = await call.say("பண்ணலாம்.")
        self.assertTrue(booked.terminal)
        self.assertEqual(call.state.callback_booked, datetime(2026, 9, 15, 10, 0, tzinfo=IST))
        self.assertEqual(call.state.disposition, "callback_scheduled")
        self.assertIn("இன்னைக்கு, Tuesday, September fifteenth", booked.then_note or "")

    async def test_an_hour_or_two_that_runs_past_calling_hours_is_the_next_morning(self) -> None:
        # Ten past five and two hours is after seven: half past six today is before the
        # time they said, so the next opening is offered.
        call = Call("ta-IN", datetime(2026, 9, 14, 17, 10, tzinfo=IST))
        await call.say("இல்ல நான் அவங்க wife பேசுறேன்")
        await call.say("அவர் இல்லை sir அவர் வெளியில் போயிருக்காரு கொஞ்சம்")
        offer = await call.say("1-2 மணி நேரம் கழிச்சு call பண்ண முடியுமா?")
        self.assertIn(
            "நாளைக்கு, Tuesday, September fifteenth, காலைல ten o'clock-க்கு", offer.spoken_override or ""
        )

    async def test_asks_that_were_talked_over_are_not_spent(self) -> None:
        """`output/demo/6bdc7e75ea9c4ea6ade802f33bdcebe3.json`.

        Two replies were talked over and each still spent an ask, so the first line the
        customer heard was the ladder's last step: a callback.
        """
        call = Call("ta-IN")
        for said in ("Hello sir", "Sollunga sollunga"):
            await call.say(said, heard=False)
        asked = await call.say("Nandan")
        self.assertNotEqual(asked.spoken_override, CALLBACK_ASK["ta-IN"].format(whom="உங்கள"))
        self.assertEqual((call.state.payment_asks, call.state.callback_asks), (1, 0))
        # Nobody heard the balance either, so this turn is still the one that says it.
        self.assertIn("two lakhs", asked.turn)

    async def test_a_greeting_nobody_heard_is_said_again_before_anything_else(self) -> None:
        """The same call: the greeting itself was talked over, and "Hello sir" confirmed identity."""
        opening = opening_line(ACCOUNT, "ta-IN")
        call = Call("ta-IN", datetime(2026, 9, 15, 7, 7, tzinfo=IST))
        call.session = CallSession(
            CallRequest("call", "sample", "Test policy", language="ta-IN", opening=opening)
        )
        for said in ("Hello sir", "Sollunga sollunga"):
            await call.say(said, heard=False)
        greeted = await call.say("Nandan")
        self.assertEqual(greeted.spoken_override, opening)
        self.assertEqual((call.state.payment_asks, call.state.callback_asks), (0, 0))
        self.assertFalse(call.state.identity_confirmed)
        asked = await call.say("ஆமா")
        self.assertIsNone(asked.spoken_override)
        self.assertTrue(call.state.identity_confirmed)
        self.assertEqual(call.state.payment_asks, 1)

    async def test_a_month_said_while_fed_up_with_the_calls_is_read_back_and_recorded(self) -> None:
        """`output/demo/ee6a8ad4005a4042ac2e8ea702862012.json`.

        Four calls already, and one month to pay: the recorded call apologized for his time
        and hung up, because the complaint closed the call and nothing read the month.
        """
        call = Call("ta-IN")
        await call.say("சொல்லுங்க சொல்லுங்க sir சொல்லுங்க சொல்லுங்க")
        month = await call.say(
            "சார் நான் already சொல்லிட்டேன் 4 வாட்டி உங்க bank-ல இருந்து call பண்ணி call பண்ணி "
            "பேசிட்டு இருக்காங்க நான் எனக்கு ஒரு 1 month ஆகும் சார் கட்டுறதுக்குன்னு சொல்லிட்டேன்"
        )
        self.assertFalse(month.terminal)
        self.assertIsNone(month.spoken_override)
        self.assertFalse(call.state.arranging_callback, "A month to pay is not a callback day")
        self.assertEqual(call.state.disposition, "conversation_completed")
        self.assertEqual(call.state.proposed_date, date(2026, 10, 14))
        self.assertEqual(call.state.proposed_span, (1, "month"))
        self.assertIn("Apologize once", month.turn)
        self.assertIn("pay by October fourteenth - in one month - but not how much", month.turn)
        self.assertNotIn("asked you something", month.turn)
        self.assertNotIn("customer_question", call.state.audit[-1].topics)
        pushed = await call.say("ஒரு 10000 கட்டுறேன்")
        self.assertIn("pay the full amount", pushed.turn)
        await call.say("அவ்வளவு தான் முடியும்")
        earlier = await call.say("அவ்வளவு தான் முடியும்")
        # A month out is past the promise window, so it is asked about once - and nothing is
        # read back on that turn, because there is no commitment to confirm until they answer.
        self.assertIn("could manage it any earlier", earlier.turn)
        self.assertFalse(earlier.requests_promise_confirmation)
        read_back = await call.say("இல்ல சார், அதுக்கு முன்னாடி முடியாது")
        # Their own month, kept: the span survives the extra turn, so they still hear the
        # words they said rather than a date they never named.
        self.assertIn("one month-ல, அதாவது October fourteenth-க்குள்ள", read_back.spoken_override or "")
        # Set by the orchestrator once the read-back has been spoken.
        call.state.promise_read_back = read_back.requests_promise_confirmation
        confirmed = await call.say("சரி")
        self.assertTrue(confirmed.terminal)
        assert call.state.confirmed_promise is not None
        self.assertEqual(
            (call.state.confirmed_promise.amount, call.state.confirmed_promise.due_date),
            (Decimal("10000"), date(2026, 10, 14)),
        )
        self.assertEqual(call.state.disposition, "promise_to_pay_confirmed")

    async def test_a_paid_claim_is_taken_down_one_detail_a_turn_and_closes(self) -> None:
        """`output/demo/2ddc80dcb9c041ed9b05c90942b882a5.json`, at the minute it was made.

        The customer said four times that he had already paid fifty thousand rupees, and the
        call asked him for money again every time - "நான் இப்ப கட்டிட்டேன்னு சொல்றேனே திருப்பி
        நீங்க கேட்டீங்கன்னா எப்படி sir பண்றது". A paid claim is now taken down one detail a
        turn - the date, then the mode, then the reference - and the call closes the moment a
        turn brings nothing back, instead of pushing on to a payment and then a callback.

        The rest of this recording's lessons live elsewhere now that the call ends here: the
        CIBIL point being made once to somebody asking for time is `CibilReminderTests`, and
        the time being asked back before it is booked is `test_a_time_named_with_the_day_is
        _booked_as_said` and the slot tables above.
        """
        call = Call("ta-IN", datetime(2026, 9, 16, 0, 34, tzinfo=IST))
        opening = await call.say("ஆமாம் sir சொல்லுங்க sir")
        self.assertNotIn("CIBIL", opening.turn)
        claim = await call.say("சார் நான் already ₹50,000 pay பண்ணிட்டேன் சார்.")
        self.assertFalse(claim.terminal)
        self.assertEqual(call.state.disposition, "payment_verification_required")
        self.assertIn("do not ask them to pay again", claim.turn)
        self.assertIn("what date they paid", claim.turn)
        # The fifty thousand he says he paid is not an offer of fifty thousand. A live call
        # was told to say what that amount "would leave" on the turn asking when he paid it.
        self.assertNotIn("They have offered", claim.turn)
        mode = await call.say("அது வந்து 10 days back பண்ணேன் சார். ஒரு UPI Google Pay-ல பண்ணிருந்தேன்.")
        self.assertFalse(mode.terminal)
        self.assertIn("how they paid", mode.turn)
        # "I paid by UPI" is how he paid, not a request for a link.
        self.assertNotIn("payment link", mode.turn)
        closed = await call.say("அது இல்ல சார் என்கிட்ட நான் மறந்துட்டேன் அது என்கிட்ட tension-ல மறந்துட்டேன்.")
        # He has run out of answers, so the asking stops rather than reaching for a third.
        self.assertTrue(closed.terminal)
        self.assertIn("will be checked against the bank record", closed.turn)
        self.assertIn("Never say the payment is missing", closed.turn)
        self.assertTrue(call.state.collection_paused)
        # Nothing about his credit, on any turn: a CIBIL warning beside a disputed payment is
        # pressure, and this call is not in a position to say the payment did not happen.
        for guidance in (opening, claim, mode, closed):
            self.assertNotIn("CIBIL", guidance.turn)
            self.assertNotIn("CIBIL", guidance.spoken_override or "")
        # One record for whoever reconciles it, carrying the answers in the order given.
        self.assertEqual([claim.kind for claim in call.state.claims], ["claims_paid"])
        detail = call.state.claims[0].detail
        self.assertIn("₹50,000 pay பண்ணிட்டேன்", detail)
        self.assertIn("UPI Google Pay", detail)


class ArrangingTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_weekend_day_is_moved_to_monday_and_booked_only_on_a_yes(self) -> None:
        call = Call.arranging()
        offer = await call.say("Saturday call பண்ணுங்க")
        assert offer.spoken_override is not None
        self.assertIn("Saturday அன்னைக்கு நாங்க call பண்ண மாட்டோம்", offer.spoken_override)
        self.assertIn("Monday, September twenty-first", offer.spoken_override)
        self.assertFalse(offer.terminal)
        self.assertIsNone(call.state.callback_booked)
        booked = await call.say("சரி")
        self.assertTrue(booked.terminal)
        self.assertEqual(call.state.callback_booked, datetime(2026, 9, 21, 11, 0, tzinfo=IST))

    async def test_a_weekday_is_never_called_a_weekend(self) -> None:
        call = Call.arranging()
        offer = await call.say("Tuesday call பண்ணுங்க")
        self.assertNotIn("call பண்ண மாட்டோம்", offer.spoken_override or "")

    async def test_a_time_before_calling_hours_is_moved_to_ten(self) -> None:
        call = Call.arranging()
        offer = await call.say("9 மணிக்கு")
        assert offer.spoken_override is not None
        self.assertIn("ten o'clock-ல இருந்து", offer.spoken_override)
        self.assertIn("Monday, September fourteenth, காலைல ten o'clock-க்கு", offer.spoken_override)
        self.assertFalse(offer.terminal)
        await call.say("ok")
        self.assertEqual(call.state.callback_booked, datetime(2026, 9, 14, 10, 0, tzinfo=IST))

    async def test_a_time_named_with_the_day_is_booked_as_said(self) -> None:
        call = Call.arranging()
        booked = await call.say("நாளைக்கு சாயங்காலம் 5 மணிக்கு")
        self.assertTrue(booked.terminal)
        self.assertEqual(booked.spoken_override, CALLBACK_NOTED["ta-IN"])
        self.assertEqual(call.state.callback_booked, datetime(2026, 9, 15, 17, 0, tzinfo=IST))
        self.assertEqual(
            booked.then_note,
            "நாளைக்கு, Tuesday, September fifteenth, சாயங்காலம் five o'clock-க்கு எங்க சக ஊழியர் "
            "உங்கள call பண்ணுவாங்க. நன்றி!",
        )

    async def test_an_english_time_named_with_the_day_is_booked_as_said(self) -> None:
        call = Call.arranging("en-IN")
        booked = await call.say("Call me Wednesday at 11")
        self.assertTrue(booked.terminal)
        self.assertEqual(call.state.callback_booked, datetime(2026, 9, 16, 11, 0, tzinfo=IST))
        self.assertEqual(
            booked.then_note,
            "A colleague will call you on Wednesday, September sixteenth, at eleven o'clock in "
            "the morning. Thank you!",
        )

    async def test_a_time_already_gone_today_is_read_back_for_the_next_day(self) -> None:
        # Ten past five: eleven o'clock is tomorrow, a day they never said, so it is read back.
        call = Call.arranging()
        call.now = datetime(2026, 9, 14, 17, 10, tzinfo=IST)
        offer = await call.say("11 மணிக்கு")
        self.assertFalse(offer.terminal)
        self.assertIsNone(call.state.callback_booked)
        self.assertEqual(
            offer.spoken_override,
            "சரி. நாளைக்கு, Tuesday, September fifteenth, காலைல eleven o'clock-க்கு உங்கள call "
            "பண்ணலாமா?",
        )

    # A slot the call had to move - here a Saturday, to the Monday - is still read back, and
    # booked only on a yes to the line that was actually heard.
    async def test_a_read_back_that_was_talked_over_is_not_booked(self) -> None:
        call = Call.arranging()
        await call.say("Saturday சாயங்காலம் 5 மணிக்கு", heard=False)
        again = await call.say("சரி")
        self.assertFalse(again.terminal)
        self.assertIsNone(call.state.callback_booked)
        self.assertIn(
            "Monday, September twenty-first, சாயங்காலம் five o'clock-க்கு", again.spoken_override or ""
        )

    async def test_lines_that_were_talked_over_never_count_against_the_customer(self) -> None:
        call = Call.arranging()
        # The question itself was talked over: what they said was not an answer to it.
        call.session.messages.pop()
        repeated = await call.say("hello?", heard=False)
        self.assertEqual(repeated.spoken_override, CALLBACK_ASK["ta-IN"].format(whom="உங்கள"))
        await call.say("Saturday சாயங்காலம் 5 மணிக்கு", heard=False)
        for interruption in ("hello?", "என்ன?"):
            again = await call.say(interruption, heard=False)
            self.assertFalse(again.terminal)
        self.assertEqual(call.state.callback_unusable, 0)
        self.assertIsNone(call.state.callback_booked)

    async def test_a_yes_said_with_a_frustrated_word_still_books(self) -> None:
        call = Call.arranging()
        await call.say("Saturday சாயங்காலம் 5 மணிக்கு")
        booked = await call.say("சரி, நீங்க தான் கூப்பிடணும்")
        self.assertTrue(booked.terminal)
        self.assertEqual(call.state.callback_booked, datetime(2026, 9, 21, 17, 0, tzinfo=IST))

    async def test_a_new_day_in_reply_to_a_read_back_is_read_back_instead(self) -> None:
        call = Call.arranging()
        await call.say("Saturday சாயங்காலம் 5 மணிக்கு")
        changed = await call.say("இல்ல, Wednesday")
        self.assertFalse(changed.terminal)
        self.assertIn(
            "Wednesday, September sixteenth, சாயங்காலம் five o'clock-க்கு", changed.spoken_override or ""
        )
        self.assertIsNone(call.state.callback_booked)

    async def test_no_time_after_the_two_times_books_eleven_and_says_so(self) -> None:
        call = Call.arranging()
        times = await call.say("Wednesday call பண்ணுங்க")
        self.assertIn("காலைல eleven o'clock-ஆ", times.spoken_override or "")
        booked = await call.say("எப்போ வேணா பரவாயில்ல")
        self.assertTrue(booked.terminal)
        self.assertEqual(call.state.callback_booked, datetime(2026, 9, 16, 11, 0, tzinfo=IST))
        self.assertIn("காலைல eleven o'clock-க்கு", booked.then_note or "")

    async def test_a_filler_after_the_two_times_books_nothing(self) -> None:
        call = Call.arranging()
        await call.say("Wednesday call பண்ணுங்க")
        hummed = await call.say("ம்ம்")
        self.assertFalse(hummed.terminal)
        self.assertIsNone(call.state.callback_booked)
        self.assertIn("காலைல eleven o'clock-ஆ", hummed.spoken_override or "")

    async def test_nothing_usable_twice_closes_without_naming_a_day(self) -> None:
        call = Call.arranging("en-IN")
        first = await call.say("I don't know")
        self.assertFalse(first.terminal)
        second = await call.say("I really can't say")
        self.assertTrue(second.terminal)
        self.assertEqual(second.spoken_override, CALLBACK_UNBOOKED["en-IN"].format(whom="you"))
        self.assertIsNone(call.state.callback_booked)
        self.assertEqual(call.state.disposition, "callback_requested")

    async def test_turning_the_callback_down_closes_it(self) -> None:
        call = Call.arranging()
        closed = await call.say("call பண்ணாதீங்க")
        self.assertTrue(closed.terminal)
        self.assertEqual(closed.spoken_override, CALLBACK_UNBOOKED["ta-IN"].format(whom="உங்கள"))

    async def test_an_amount_offered_mid_way_goes_to_the_negotiation(self) -> None:
        call = Call.arranging("en-IN")
        guidance = await call.say("Actually I can pay 5000 by Friday")
        self.assertFalse(call.state.arranging_callback)
        self.assertIsNone(guidance.spoken_override)
        self.assertEqual(call.state.proposed_amount, Decimal("5000"))

    async def test_a_customer_who_asks_for_a_call_on_a_day_starts_it_themselves(self) -> None:
        call = Call("en-IN")
        await call.say("Yes, speaking")
        guidance = await call.say("I'm busy, call me Monday at 5")
        # The day and the time are both theirs, so it is booked there and then.
        self.assertTrue(guidance.terminal)
        self.assertEqual(call.state.callback_booked, datetime(2026, 9, 21, 17, 0, tzinfo=IST))
        self.assertIn(
            "Monday, September twenty-first, at five o'clock in the evening", guidance.then_note or ""
        )

    async def test_wanting_to_talk_now_stands_the_callback_down_and_the_call_goes_on(self) -> None:
        # `output/demo/6bdc7e75ea9c4ea6ade802f33bdcebe3.json`: told twice to just talk, the
        # call offered Wednesday at eleven and then closed on a colleague calling back.
        for said in (
            "No, no, you can talk to me. I am I am the person that you are referring to.",
            "No no no, I I said you can talk to me. I don't want a call back. You can talk to me right now.",
        ):
            with self.subTest(said=said):
                call = Call.arranging("en-IN")
                # The ladder had reached its last step, which is what asked for the callback.
                call.state.payment_asks = 3
                guidance = await call.say(said)
                self.assertIsNone(guidance.spoken_override)
                self.assertFalse(guidance.terminal)
                self.assertFalse(call.state.arranging_callback)
                self.assertIsNone(call.state.callback_booked)
                self.assertEqual(call.state.disposition, "conversation_completed")
                self.assertEqual(call.state.payment_asks, 1)
                self.assertIn("rather talk now than be called back", guidance.turn)

    async def test_a_day_already_gone_is_never_read_back(self) -> None:
        call = Call.arranging()
        # Held from an earlier answer, as the recorded call held the first of February.
        call.state.callback_day = date(2026, 2, 2)
        call.state.callback_kind = "times"
        again = await call.say("தெரியல sir")
        self.assertNotIn("February", again.spoken_override or "")
        self.assertIn("நாளைக்கு, Tuesday, September fifteenth", again.spoken_override or "")
        self.assertIsNone(call.state.callback_booked)

    async def test_somebody_answering_for_him_who_wants_no_call_back_gets_none_booked(self) -> None:
        # Offered two times on a day, an answer with neither books the first: never when
        # the answer was that no call back is wanted.
        call = Call("ta-IN")
        await call.say("இல்ல நான் அவங்க wife பேசுறேன்")
        await call.say("அவர் இல்லை sir அவர் வெளியில் போயிருக்காரு")
        await call.say("நாளைக்கு")
        closed = await call.say("You can talk to me, I don't want a call back")
        self.assertTrue(closed.terminal)
        self.assertIsNone(call.state.callback_booked)
        self.assertEqual(closed.spoken_override, CALLBACK_UNBOOKED["ta-IN"].format(whom="Shankar-அ"))
        self.assertNotIn("two lakhs", closed.turn)


class CibilReminderTests(unittest.IsolatedAsyncioTestCase):
    """A customer who means to pay and asks for more time hears about their CIBIL score once."""

    @staticmethod
    async def confirmed(language: str = "ta-IN") -> Call:
        """Return a call whose customer has just confirmed who they are."""
        call = Call(language)
        await call.say("ஆமா sir சொல்லுங்க sir" if language == "ta-IN" else "Yes, speaking")
        return call

    async def test_meaning_to_pay_and_asking_for_time_hears_it_once(self) -> None:
        call = await self.confirmed()
        first = await call.say("கொஞ்சம் arrange பண்ணனும் சார், time வேணும்")
        self.assertIn("affecting their CIBIL score", first.turn)
        self.assertIn(CIBIL_REMINDER["ta-IN"], first.turn)
        again = await call.say("இன்னும் கொஞ்சம் time வேணும் சார், arrange பண்ணிட்டு கட்டுறேன்")
        self.assertNotIn("CIBIL", again.turn)
        self.assertNotIn("CIBIL", again.spoken_override or "")

    async def test_only_somebody_who_says_they_will_pay_hears_it(self) -> None:
        for said, reminded in (
            ("Give me some time, I'll pay after my salary", True),
            ("Not now, I am really busy", False),
        ):
            with self.subTest(said=said):
                call = await self.confirmed("en-IN")
                guidance = await call.say(said)
                self.assertEqual("affecting their CIBIL score" in guidance.turn, reminded)

    async def test_a_payment_date_more_than_a_week_off_is_asking_for_time(self) -> None:
        for said, reminded in (("ஒரு 1 month-ல கட்டுறேன்", True), ("3 நாள்ல கட்டுறேன்", False)):
            with self.subTest(said=said):
                call = await self.confirmed()
                guidance = await call.say(said)
                self.assertEqual("affecting their CIBIL score" in guidance.turn, reminded)

    async def test_a_refusal_that_already_made_the_point_is_not_followed_by_it(self) -> None:
        call = await self.confirmed()
        refused = await call.say("கட்ட முடியாது")
        self.assertIn("affecting their CIBIL score", refused.turn)
        later = await call.say("கொஞ்சம் arrange பண்ணனும், time வேணும்")
        self.assertNotIn("CIBIL", later.turn)
        self.assertNotIn("CIBIL", later.spoken_override or "")

    async def test_nobody_hears_it_beside_a_hardship_or_when_answering_for_the_customer(self) -> None:
        call = await self.confirmed()
        hardship = await call.say("வேலை போய்விட்டது, கொஞ்சம் time வேணும்")
        self.assertNotIn("CIBIL", hardship.turn)
        call = Call("ta-IN")
        await call.say("இல்ல நான் அவங்க wife பேசுறேன்")
        wife = await call.say("அவர் arrange பண்ணிட்டு கட்டுவாரு, கொஞ்சம் time வேணும்")
        self.assertNotIn("CIBIL", wife.turn)
        self.assertNotIn("CIBIL", wife.spoken_override or "")
        self.assertFalse(call.state.cibil_stated)

    async def test_a_reminder_that_was_talked_over_is_said_again(self) -> None:
        call = await self.confirmed()
        await call.say("கொஞ்சம் arrange பண்ணனும் சார், time வேணும்", heard=False)
        again = await call.say("time வேணும் சார், arrange பண்ணிட்டு கட்டுறேன்")
        self.assertIn("affecting their CIBIL score", again.turn)


class BookingRecordTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_model_cannot_book_a_second_callback(self) -> None:
        session = CallSession(CallRequest("call", "sample", "Test policy"))
        session.conversation.callback_booked = datetime(2026, 9, 24, 17, 0, tzinfo=IST)
        result = json.loads(
            await ActionGate(session).execute(
                ToolCall("id", "schedule_callback", json.dumps({"when": "2026-09-25T11:00:00"}))
            )
        )
        self.assertFalse(result["ok"])
        self.assertIn("already booked", result["error"])

    def test_the_outcome_carries_the_booking(self) -> None:
        booked = datetime(2026, 9, 24, 17, 0, tzinfo=IST)
        outcome = CallOutcome(
            "call", "sample", CallStatus.COMPLETED, "callback_scheduled", "", MONDAY, MONDAY, (),
            callback_at=booked,
        )  # fmt: skip
        self.assertEqual(decode_outcome(encode_outcome(outcome)).callback_at, booked)
