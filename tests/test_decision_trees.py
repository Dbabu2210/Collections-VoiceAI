"""The Bucket X decision trees, in English and in Tamil.

Five branches, each driven a customer turn at a time:

- Paying at the branch, in cash or through a field visit: take the date and the mode,
  log the visit request, and read the full EMI back as the promise. Never a link.
- A part payment offered on their own: Try 1 on the charges, Try 2 on family support or a
  later date, and their own amount taken after that.
- Hardship: three loops, each opening with empathy, and a date at any of them is the full
  EMI promised. No date after three and the call asks for a part.
- Restructuring, an EMI date change, a moratorium or a foreclosure: logged, and closed on
  a callback.
- A dispute: acknowledged, what it is about taken down, and an executive calls back.

These assert what each turn tells the bot to say, which is what the customer hears.
"""

import json
import unittest
from datetime import datetime
from decimal import Decimal
from typing import Optional
from unittest import mock

from voice_agent.personas import service as service_module
from voice_agent.personas.actions import ActionGate
from voice_agent.personas.assessment import LocalTurnAnalyzer
from voice_agent.personas.evidence import LocalEvidenceStore
from voice_agent.personas.models import (
    AccountEvidence,
    CustomerProfile,
    Guidance,
    PaymentStatus,
    ToolCall,
)
from voice_agent.personas.scheduling import IST, clock
from voice_agent.personas.service import PersonaService
from voice_agent.shared.models import CallRequest, CallSession, Message, Role

MONDAY = datetime(2026, 9, 28, 11, 0, tzinfo=IST)
LANGUAGES = ("en-IN", "ta-IN")


def turn_block(guidance: Guidance) -> str:
    """Return only this turn's generated instructions, not the static prompt."""
    return guidance.full_prompt.split("## This turn")[1].split("## Evidence")[0]


def account() -> AccountEvidence:
    """Return a loan with a bounced EMI of four thousand on a larger balance."""
    return AccountEvidence(
        account_id="sample",
        last_four="1234",
        dpd=12,
        outstanding_amount=Decimal("48000"),
        emi_amount=Decimal("4000"),
        payment_status=PaymentStatus.UNKNOWN,
        source="test fixture",
    )


class Call:
    """One call on the bounced loan, with the clock pinned to a Monday morning in IST."""

    def __init__(self, language: str = "en-IN", evidence: Optional[AccountEvidence] = None) -> None:
        self.service = PersonaService(
            LocalTurnAnalyzer(), LocalEvidenceStore({"sample": evidence or account()})
        )
        self.session = CallSession(
            CallRequest("call", "sample", "Test policy", language=language)
        )

    @property
    def state(self):  # type: ignore[no-untyped-def]
        """Return the policy memory this call has accumulated."""
        return self.session.conversation

    async def say(self, text: str) -> Guidance:
        """Advance the conversation by one customer turn and return the reply plan."""
        self.session.messages.append(Message(Role.USER, text))
        with mock.patch.object(service_module, "clock", lambda now=None: clock(MONDAY)):
            guidance = await self.service.guide(self.session)
        self.session.messages.append(
            Message(Role.ASSISTANT, guidance.spoken_override or "acknowledged")
        )
        if guidance.requests_promise_confirmation:
            # What the orchestrator does once the read-back has been played in full.
            self.state.promise_read_back = True
        return guidance

    def claim(self, kind: str) -> Optional[str]:
        """Return the detail recorded under that claim kind, or None if there is none."""
        return next((claim.detail for claim in self.state.claims if claim.kind == kind), None)


# What the customer says for each step, in each language.
SAID = {
    "branch": {"en-IN": "I will pay at the branch", "ta-IN": "நான் branch-ல வந்து கட்டுறேன்"},
    "cash_visit": {
        "en-IN": "Send someone to collect the cash from my home",
        "ta-IN": "ஆள அனுப்புங்க, வீட்டுக்கு வந்து வாங்கிக்கோங்க",
    },
    "date": {"en-IN": "I can pay in 5 days", "ta-IN": "5 நாள்ல கட்டுறேன்"},
    "yes": {"en-IN": "Yes, correct", "ta-IN": "ஆமா சரி"},
    "part": {"en-IN": "I can pay 2000 in 5 days", "ta-IN": "5 நாள்ல 2000 கட்ட முடியும்"},
    "hold": {"en-IN": "No, only 2000", "ta-IN": "அவ்வளவு தான் முடியும்"},
    "full": {"en-IN": "Okay, I will pay the full amount", "ta-IN": "சரி, full-ஆ கட்டுறேன்"},
    "hardship": {
        "en-IN": "I lost my job last month, I can't pay",
        "ta-IN": "வேலை போயிடுச்சு, கட்ட முடியல",
    },
    "unsure": {"en-IN": "I really don't know", "ta-IN": "தெரியல"},
    "restructure": {
        "en-IN": "Can you change my EMI date to the 20th",
        "ta-IN": "EMI date மாத்த முடியுமா",
    },
    "dispute_amount": {"en-IN": "The amount is wrong", "ta-IN": "அந்த amount தப்பு"},
    "dispute_vague": {"en-IN": "I dispute this", "ta-IN": "நீங்க சொல்றது சரியில்ல, சொன்னது வேற"},
}


class PayInPersonTests(unittest.IsolatedAsyncioTestCase):
    """Branch, cash or a field visit: date and mode, a visit request, and the full EMI."""

    async def test_a_branch_payment_is_asked_its_date_then_read_back_as_the_full_emi(self) -> None:
        for language in LANGUAGES:
            with self.subTest(language=language):
                call = Call(language)
                asked = await call.say(SAID["branch"][language])
                block = turn_block(asked)
                self.assertIn("pay at the branch", block)
                self.assertIn("Ask only what date", block)
                self.assertIn("the full EMI of four thousand rupees", block)
                self.assertIn("do not offer a payment link", block)
                self.assertEqual(call.state.visit_mode, "branch")
                self.assertIn("mode: branch", call.claim("visit_request") or "")
                dated = await call.say(SAID["date"][language])
                self.assertTrue(dated.requests_promise_confirmation)
                self.assertEqual(call.state.pending_promise.amount, Decimal("4000"))
                confirmed = await call.say(SAID["yes"][language])
                self.assertTrue(confirmed.terminal)
                self.assertEqual(call.state.disposition, "promise_to_pay_confirmed")
                self.assertEqual(call.state.confirmed_promise.amount, Decimal("4000"))

    async def test_a_field_visit_is_its_own_mode_and_gets_no_payment_link(self) -> None:
        for language in LANGUAGES:
            with self.subTest(language=language):
                call = Call(language)
                await call.say(SAID["cash_visit"][language])
                self.assertEqual(call.state.visit_mode, "field_visit")
                self.assertNotIn("Offer the approved payment link", turn_block(
                    await call.say("How can I pay, UPI?")
                ))
                result = json.loads(
                    await ActionGate(call.session).execute(
                        ToolCall("id-1", "send_payment_link", "{}")
                    )
                )
                self.assertFalse(result["ok"])
                self.assertIn("pay in person", result["error"])

    async def test_cash_already_given_to_an_agent_is_a_claim_not_a_visit(self) -> None:
        call = Call()
        await call.say("I gave the cash to your agent last week")
        self.assertEqual(call.state.visit_mode, "")
        self.assertEqual(call.state.claim_kind, "cash_claim")


class PartPaymentTests(unittest.IsolatedAsyncioTestCase):
    """Two tries for the full EMI, then their own amount."""

    async def test_try_one_then_try_two_then_their_amount_is_read_back(self) -> None:
        for language in LANGUAGES:
            with self.subTest(language=language):
                call = Call(language)
                first = await call.say(SAID["part"][language])
                self.assertIn("further late charges", turn_block(first))
                self.assertIn("the full EMI", turn_block(first))
                self.assertFalse(first.requests_promise_confirmation)
                second = await call.say(SAID["hold"][language])
                self.assertIn("support from family", turn_block(second))
                self.assertNotIn("further late charges", turn_block(second))
                self.assertFalse(second.requests_promise_confirmation)
                kept = await call.say(SAID["hold"][language])
                self.assertTrue(kept.requests_promise_confirmation)
                self.assertEqual(call.state.pending_promise.amount, Decimal("2000"))

    async def test_agreeing_at_try_two_is_the_full_emi_promised(self) -> None:
        for language in LANGUAGES:
            with self.subTest(language=language):
                call = Call(language)
                await call.say(SAID["part"][language])
                await call.say(SAID["hold"][language])
                full = await call.say(SAID["full"][language])
                self.assertTrue(full.requests_promise_confirmation)
                self.assertEqual(call.state.pending_promise.amount, Decimal("4000"))

    async def test_an_offer_of_the_full_emi_is_not_pushed_at_all(self) -> None:
        call = Call()
        guidance = await call.say("I can pay 4000 in 5 days")
        self.assertTrue(guidance.requests_promise_confirmation)
        self.assertEqual(call.state.full_tries, 0)


class HardshipTests(unittest.IsolatedAsyncioTestCase):
    """Three loops of empathy, each asking for a date for the full EMI, then a part."""

    async def test_three_loops_then_the_partial_fallback(self) -> None:
        for language in LANGUAGES:
            with self.subTest(language=language):
                call = Call(language)
                one = await call.say(SAID["hardship"][language])
                block = turn_block(one)
                self.assertIn("empathy", block)
                self.assertIn("what date paying the full EMI", block)
                self.assertNotIn("CIBIL", block)
                self.assertEqual(call.state.refusals, 0, "A hardship is not the refusal ladder")
                two = await call.say(SAID["unsure"][language])
                self.assertIn("waiting adds late charges", turn_block(two))
                self.assertIn("CIBIL", turn_block(two))
                three = await call.say(SAID["unsure"][language])
                # Ten days from Monday, September twenty-eighth.
                self.assertIn("any date up to October eighth", turn_block(three))
                fallback = await call.say(SAID["unsure"][language])
                self.assertIn("how much they could manage", turn_block(fallback))
                self.assertTrue(call.state.partial_fallback)
                for guidance in (one, two, three, fallback):
                    self.assertFalse(guidance.terminal)
                    self.assertFalse(guidance.requests_promise_confirmation)
                # A part offered now is taken without a try for the full EMI.
                offered = await call.say(SAID["part"][language])
                self.assertTrue(offered.requests_promise_confirmation)
                self.assertEqual(call.state.full_tries, 0)

    async def test_a_date_at_any_loop_is_the_full_emi_promised(self) -> None:
        for language in LANGUAGES:
            with self.subTest(language=language):
                call = Call(language)
                await call.say(SAID["hardship"][language])
                await call.say(SAID["unsure"][language])
                dated = await call.say(SAID["date"][language])
                self.assertTrue(dated.requests_promise_confirmation)
                self.assertEqual(call.state.pending_promise.amount, Decimal("4000"))
                confirmed = await call.say(SAID["yes"][language])
                self.assertEqual(call.state.disposition, "promise_to_pay_confirmed")
                self.assertTrue(confirmed.terminal)


class RecordedHardshipCallTests(unittest.IsolatedAsyncioTestCase):
    """`output/demo/735f4f278e274035b8f013d3952c3872.json`.

    An eighteen-year-overdue card. The customer said they were in difficulty, then unwell,
    then "முடியாது" twice - and heard the full two lakhs and more asked for by a date three
    turns running, the figure said each time.
    """

    CARD = AccountEvidence(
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

    async def test_two_plain_noes_end_the_loops_and_the_figure_is_never_repeated(self) -> None:
        call = Call("ta-IN", self.CARD)
        await call.say("ஆமா sir சொல்லுங்க")
        self.assertTrue(call.state.amount_explained)
        figure = "two lakhs"
        one = await call.say(
            "Sir நான் already கஷ்டத்துல இருக்கேன் sir என்னால கொஞ்சம் கட்டுறது கொஞ்சம் கஷ்டம் sir"
        )
        # Read as the hardship it is, so the first reply is empathy and a date, not CIBIL.
        self.assertIn("hardship", call.state.audit[-1].topics)
        self.assertNotIn("CIBIL", turn_block(one))
        two = await call.say(
            "இல்லை sir நான் already பயங்கர பிரச்சனையில் இருக்கேன் நான் இப்போ ரொம்ப stress-ஆக "
            "இருக்கு வேற எனக்கு weight-லாம் உடம்பு சரியில்லை"
        )
        self.assertIn("waiting adds late charges", turn_block(two))
        three = await call.say("இல்லை sir என்னால் இப்போ கஷ்டம் முடியாது sir கஷ்டம் sir")
        self.assertIn("any date up to", turn_block(three))
        # The second plain no: the call stops asking for the full balance.
        fallback = await call.say("இல்ல sir என்னால முடியாது sir sorry")
        self.assertIn("how much they could manage", turn_block(fallback))
        self.assertTrue(call.state.partial_fallback)
        for guidance in (one, two, three, fallback):
            self.assertNotIn(figure, turn_block(guidance))
            self.assertIn("do not say it, or any other rupee amount, again", turn_block(guidance))

    async def test_a_flat_no_on_every_loop_asks_for_the_full_payment_only_twice(self) -> None:
        call = Call("ta-IN", self.CARD)
        await call.say("ஆமா sir சொல்லுங்க")
        asked = [await call.say("உடம்பு சரியில்ல sir")]
        for _ in range(2):
            asked.append(await call.say("இல்ல sir முடியாது"))
        full_asks = [g for g in asked if "the full amount" in turn_block(g)]
        self.assertEqual(len(full_asks), 2)
        self.assertIn("how much they could manage", turn_block(asked[-1]))


class SuspectedScamCallTests(unittest.IsolatedAsyncioTestCase):
    """`output/demo/ac9b79b721dd4f038d85eadaa6aae97d.json`.

    The account holder said the call looked like a fraud number. The call apologized for a
    wrong number, escalated, apologized and said goodbye again, and when the customer
    swore and said to put the phone down, promised to stop a third time and did not.
    """

    async def test_a_fraud_number_worry_is_answered_not_apologized_for(self) -> None:
        call = Call("ta-IN", RecordedHardshipCallTests.CARD)
        guidance = await call.say(
            "Sir நான் இது எனக்கு இது ஏதோ fraud number மாதிரி யார் sir என் number கொடுத்தா "
            "fraud-ன்னு நினைக்கிறேன் நான்"
        )
        block = turn_block(guidance)
        topics = call.state.audit[-1].topics
        self.assertIn("suspects_scam", topics)
        self.assertNotIn("fraud", topics)
        self.assertNotIn("wrong_person", topics)
        self.assertFalse(guidance.terminal)
        self.assertIn("This is not a wrong number", block)
        self.assertIn("number on the back of their card", block)
        self.assertNotEqual(call.state.disposition, "specialist_review_required")
        self.assertFalse(call.state.collection_paused)

    async def test_still_suspicious_after_the_reassurance_ends_politely(self) -> None:
        call = Call()
        await call.say("Is this a scam call? Who gave you my number?")
        closed = await call.say("I don't believe you, this is a fake call")
        self.assertTrue(closed.terminal)
        self.assertEqual(call.state.disposition, "customer_suspects_scam")

    async def test_put_the_phone_down_with_an_insult_ends_the_call(self) -> None:
        call = Call("ta-IN", RecordedHardshipCallTests.CARD)
        guidance = await call.say("Phone-அ வைடா புண்ட")
        self.assertTrue(guidance.terminal)

    async def test_put_the_phone_down_on_its_own_ends_the_call(self) -> None:
        call = Call("ta-IN", RecordedHardshipCallTests.CARD)
        guidance = await call.say("போனை வை")
        self.assertTrue(guidance.terminal)
        self.assertEqual(call.state.disposition, "customer_requested_stop")


class RestructureTests(unittest.IsolatedAsyncioTestCase):
    """Outside the bot's scope: logged for the lender, and the call ends on a callback."""

    async def test_an_emi_date_change_is_logged_and_the_call_closes(self) -> None:
        for language in LANGUAGES:
            with self.subTest(language=language):
                call = Call(language)
                guidance = await call.say(SAID["restructure"][language])
                block = turn_block(guidance)
                self.assertTrue(guidance.terminal)
                self.assertIn("outside what this call can do", block)
                self.assertIn("colleague will call them back", block)
                self.assertEqual(call.state.disposition, "restructure_request")
                self.assertIsNotNone(call.claim("restructure_request"))

    async def test_a_foreclosure_or_moratorium_is_the_same_request(self) -> None:
        for said in ("I want to foreclose the loan", "Can I get a moratorium"):
            with self.subTest(said=said):
                call = Call()
                guidance = await call.say(said)
                self.assertTrue(guidance.terminal)
                self.assertEqual(call.state.disposition, "restructure_request")


class DisputeTests(unittest.IsolatedAsyncioTestCase):
    """Acknowledged, never argued; its nature taken down; an executive calls back."""

    async def test_a_dispute_that_says_what_is_wrong_closes_at_once(self) -> None:
        for language in LANGUAGES:
            with self.subTest(language=language):
                call = Call(language)
                guidance = await call.say(SAID["dispute_amount"][language])
                block = turn_block(guidance)
                self.assertTrue(guidance.terminal)
                self.assertIn("They dispute the amount", block)
                self.assertIn("without arguing", block)
                self.assertIn("an executive will call them back at a better time", block)
                self.assertEqual(call.state.disposition, "dispute_raised")
                self.assertTrue((call.claim("dispute") or "").startswith("amount"))

    async def test_a_vague_dispute_is_asked_once_what_is_wrong(self) -> None:
        call = Call()
        asked = await call.say(SAID["dispute_vague"]["en-IN"])
        self.assertFalse(asked.terminal)
        self.assertIn("what exactly seems wrong", turn_block(asked))
        self.assertNotIn("Read back", turn_block(asked))
        closed = await call.say("You added a penalty I never agreed to")
        self.assertTrue(closed.terminal)
        self.assertEqual(call.state.disposition, "dispute_raised")
        self.assertIsNotNone(call.claim("dispute"))

    async def test_a_tamil_misselling_complaint_is_taken_down_as_one(self) -> None:
        call = Call("ta-IN")
        guidance = await call.say(SAID["dispute_vague"]["ta-IN"])
        self.assertTrue(guidance.terminal)
        self.assertTrue((call.claim("dispute") or "").startswith("misselling"))

    async def test_saying_the_charges_are_wrong_is_a_dispute_not_a_waiver(self) -> None:
        call = Call()
        guidance = await call.say("These charges are wrong, please waive them")
        self.assertTrue(guidance.terminal)
        self.assertIsNone(call.claim("waiver_requested"))
        self.assertTrue((call.claim("dispute") or "").startswith("charges"))


if __name__ == "__main__":
    unittest.main()
