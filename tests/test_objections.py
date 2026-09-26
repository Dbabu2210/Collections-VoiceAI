"""Where each objection on a bounce call sends the conversation.

Five of the six things a customer says first are not refusals - "the balance was there",
"I gave the cash to your agent", "can you waive the charge", "I didn't know" - and each one
has a direction it must end up facing. Three of them converge: the objection is answered and
the same turn still asks for the full EMI on a date. Two of them close: a payment the bank
cannot see is taken down as a claim and checked by somebody else, never argued with.

These assert the direction rather than the wording, which is the part that used to go wrong:
a technical bounce silenced the payment ask entirely, because the words for it also matched a
returned payment, and a request to waive a five hundred rupee bounce charge was refused as if
it were a settlement.
"""

import unittest
from datetime import date, timedelta
from decimal import Decimal
from typing import Optional

from voice_agent.personas.assessment import LocalTurnAnalyzer
from voice_agent.personas.evidence import LocalEvidenceStore
from voice_agent.personas.models import AccountEvidence, Guidance, PaymentStatus
from voice_agent.personas.scheduling import clock
from voice_agent.personas.service import PersonaService
from voice_agent.shared.models import CallRequest, CallSession, Message, Role

WINDOW = 10


def turn_block(guidance: Guidance) -> str:
    """Return only this turn's generated instructions, not the static prompt.

    The static prompt discusses already-paid claims and settlements in general terms, so
    asserting against the whole prompt would match wording that is always present.
    """
    return guidance.full_prompt.split("## This turn")[1].split("## Evidence")[0]


def account(dpd: int = 12, status: PaymentStatus = PaymentStatus.UNKNOWN) -> AccountEvidence:
    """Return one bounced current-month EMI account, overdue enough to ask about."""
    return AccountEvidence(
        account_id="sample",
        last_four="1234",
        dpd=dpd,
        outstanding_amount=Decimal("48000"),
        emi_amount=Decimal("4000"),
        payment_status=status,
        source="test fixture",
    )


class Call:
    """One call on the bounced account, driven a customer turn at a time."""

    def __init__(self, status: PaymentStatus = PaymentStatus.UNKNOWN) -> None:
        self.service = PersonaService(
            LocalTurnAnalyzer(), LocalEvidenceStore({"sample": account(status=status)})
        )
        self.session = CallSession(CallRequest("call", "sample", "Test policy"))

    @property
    def state(self):  # type: ignore[no-untyped-def]
        """Return the policy memory this call has accumulated."""
        return self.session.conversation

    async def say(self, text: str) -> Guidance:
        """Advance the conversation by one customer turn and return the reply plan."""
        self.session.messages.append(Message(Role.USER, text))
        guidance = await self.service.guide(self.session)
        self.session.messages.append(
            Message(Role.ASSISTANT, guidance.spoken_override or "acknowledged")
        )
        return guidance

    def claim(self, kind: str) -> Optional[str]:
        """Return the detail recorded under that claim kind, or None if there is none."""
        return next((claim.detail for claim in self.state.claims if claim.kind == kind), None)


class ConvergingObjectionTests(unittest.IsolatedAsyncioTestCase):
    """The objections that are answered and then still ask for the EMI.

    The assertion that matters in each is the last one: the same turn that acknowledges the
    objection also asks for the money. Acknowledging without asking is how a call spends a
    turn being agreeable and ends with nothing.
    """

    async def test_a_technical_bounce_is_acknowledged_and_the_emi_still_asked_for(self) -> None:
        call = Call()
        guidance = await call.say("The balance was there in my account, your NACH failed")
        block = turn_block(guidance)
        self.assertIn("the debit is what failed", block)
        self.assertIn("do not suggest the money was not there", block)
        # The whole point: collection is not paused and the ask is on this same turn.
        self.assertFalse(guidance.terminal)
        self.assertFalse(call.state.collection_paused)
        self.assertIn("what date they can pay the full EMI", block)
        self.assertEqual(
            call.claim("technical_bounce"),
            "The balance was there in my account, your NACH failed",
        )

    async def test_a_technical_bounce_is_not_read_as_a_returned_payment(self) -> None:
        # "My payment failed" matches RETURNED_PAYMENT too, and that topic makes the promise
        # policy stand aside - so before this the call acknowledged the bounce and then asked
        # for nothing at all, on the one turn the customer was most likely to agree a date.
        call = Call()
        guidance = await call.say("My payment failed but the balance was there, it was your NACH")
        block = turn_block(guidance)
        self.assertNotIn("returned_payment", call.state.audit[-1].topics)
        self.assertFalse(call.state.collection_paused)
        self.assertNotEqual(call.state.disposition, "payment_verification_required")
        self.assertIn("what date they can pay the full EMI", block)

    async def test_a_cancelled_mandate_is_flagged_for_a_fix_and_never_promised_one(self) -> None:
        call = Call()
        guidance = await call.say("I cancelled the auto debit mandate last month")
        block = turn_block(guidance)
        self.assertIn("have the mandate looked at", block)
        self.assertIn("Never say it has been fixed", block)
        self.assertEqual(call.claim("mandate_fix"), "I cancelled the auto debit mandate last month")
        self.assertIsNotNone(call.claim("technical_bounce"))
        self.assertFalse(guidance.terminal)
        self.assertIn("what date they can pay the full EMI", block)

    async def test_a_charge_waiver_is_logged_and_not_refused_as_a_settlement(self) -> None:
        call = Call()
        guidance = await call.say("Can you waive the bounce charge for me?")
        block = turn_block(guidance)
        self.assertIn("cannot promise a waiver", block)
        self.assertIn("noted for review", block)
        self.assertEqual(call.claim("waiver_requested"), "Can you waive the bounce charge for me?")
        # The regression. "waive" matches the settlement pattern, so this used to be answered
        # "I cannot approve a settlement" - a write-off refused to a question about a fee.
        self.assertNotIn("settlement", call.state.audit[-1].topics)
        self.assertNotIn("cannot approve a settlement", block)
        self.assertNotEqual(call.state.disposition, "settlement_review_required")
        self.assertFalse(guidance.terminal)
        self.assertIn("full EMI", block)

    async def test_a_settlement_is_still_a_settlement(self) -> None:
        # The narrowing must not cost the real thing: asking for part of the debt to be
        # dropped is not a charge waiver and still goes for review.
        call = Call()
        await call.say("Can I settle this for the principal only?")
        self.assertEqual(call.state.disposition, "settlement_review_required")
        self.assertIsNone(call.claim("waiver_requested"))

    async def test_not_knowing_it_bounced_is_explained_once_and_then_asked(self) -> None:
        call = Call()
        guidance = await call.say("I did not know it bounced, nobody told me")
        block = turn_block(guidance)
        self.assertIn("did not go through", block)
        self.assertIn("No blame", block)
        self.assertFalse(guidance.terminal)
        self.assertIn("what date they can pay", block)

    async def test_a_low_balance_is_unawareness_but_no_money_is_a_hardship(self) -> None:
        # These two are a sentence apart and must not be read alike: a short balance on one
        # day is explained and asked about, while no income is a hardship, which is handled
        # gently and never nudged. UNAWARE deliberately sits below HARDSHIP in the chain.
        short = Call()
        await short.say("My balance was low that day")
        self.assertEqual(short.state.persona, "empathetic_collector")
        broke = Call()
        await broke.say("I have no money, I lost my job")
        self.assertEqual(broke.state.persona, "hardship_support")

    async def test_a_technical_bounce_hears_nothing_about_its_cibil_score(self) -> None:
        # Their debit failed through no fault they can see. A credit warning on top of that
        # is the call retaliating for having been contradicted.
        call = Call()
        guidance = await call.say("The balance was available, your auto debit never ran")
        self.assertNotIn("CIBIL", guidance.turn)


class ClaimTests(unittest.IsolatedAsyncioTestCase):
    """The claims the call cannot check, and therefore must not argue with.

    Taken down one detail a turn, because the prompt allows one question a turn and because
    three questions fired at somebody who has just said they paid reads as an interrogation.
    """

    async def test_an_already_paid_claim_is_asked_for_date_then_mode_then_reference(self) -> None:
        call = Call()
        first = await call.say("I already paid this")
        self.assertIn("what date they paid", turn_block(first))
        self.assertIn("do not ask them to pay again", turn_block(first))
        self.assertFalse(first.terminal)
        second = await call.say("I paid it on the fifth")
        self.assertIn("how they paid", turn_block(second))
        self.assertFalse(second.terminal)
        third = await call.say("Through the bank app")
        self.assertIn("payment reference", turn_block(third))
        self.assertFalse(third.terminal)
        closed = await call.say("The reference is ending 4471")
        self.assertTrue(closed.terminal)
        self.assertIn("will be checked against the bank record", turn_block(closed))
        self.assertEqual(call.state.disposition, "payment_verification_required")
        detail = call.claim("claims_paid") or ""
        for answer in ("on the fifth", "bank app", "4471"):
            self.assertIn(answer, detail)

    async def test_a_paid_claim_closes_the_moment_the_customer_runs_out_of_answers(self) -> None:
        call = Call()
        await call.say("I already paid this")
        closed = await call.say("I don't remember the date, I don't have it")
        # Somebody who cannot find a three-week-old reference is the ordinary case, not a
        # suspect, so the asking stops rather than working through the list.
        self.assertTrue(closed.terminal)
        self.assertIn("will be checked against the bank record", turn_block(closed))
        self.assertIn("Never say the payment is missing", turn_block(closed))

    async def test_the_date_inside_a_paid_claim_is_not_taken_as_a_promise_to_pay(self) -> None:
        # The turns that answer a claim carry no claim words of their own, so without the
        # latch the date they paid on is read as the date they promise to pay.
        call = Call()
        await call.say("I already paid this")
        answered = await call.say("I paid it on the fifth")
        self.assertFalse(answered.requests_promise_confirmation)
        self.assertIsNone(call.state.pending_promise)
        self.assertIsNone(call.state.confirmed_promise)
        self.assertEqual(call.state.claim_kind, "claims_paid")

    async def test_a_verified_payment_is_thanked_and_never_asked_about(self) -> None:
        call = Call(status=PaymentStatus.VERIFIED)
        guidance = await call.say("I already paid this")
        self.assertEqual(call.state.disposition, "payment_record_verified")
        self.assertTrue(call.state.collection_paused)
        self.assertNotIn("what date they paid", turn_block(guidance))

    async def test_cash_given_to_an_agent_is_flagged_for_reconciliation_and_fraud(self) -> None:
        call = Call()
        first = await call.say("I gave the cash to your agent who came home")
        block = turn_block(first)
        self.assertIn("handed cash to somebody collecting for the bank", block)
        self.assertIn("who took the cash", block)
        self.assertIn("do not suggest it was never passed on", block)
        self.assertEqual(call.state.disposition, "field_collection_reconciliation")
        self.assertIsNotNone(call.claim("cash_claim"))
        self.assertIn("verify the collecting agent", call.claim("suspected_fraud") or "")
        # Never a demand for the money a second time, on any turn of this.
        self.assertNotIn("how much", block.lower())
        closed = await call.say("I don't remember who it was")
        self.assertTrue(closed.terminal)
        self.assertIn("checked with the agent", turn_block(closed))

    async def test_a_cash_claim_is_not_read_as_an_ordinary_paid_claim(self) -> None:
        # "I gave cash" matches ALREADY_PAID as well, and the two go to different people:
        # one to whoever reconciles the bank record, one to whoever checks the agent.
        call = Call()
        await call.say("I paid it in cash to your collector")
        self.assertEqual(call.state.claim_kind, "cash_claim")
        self.assertIsNone(call.claim("claims_paid"))

    async def test_a_figure_inside_a_paid_claim_is_not_read_as_an_offer(self) -> None:
        # A live call was told to say what fifty thousand rupees "would leave" on the very
        # turn it was asking when that fifty thousand had been paid.
        call = Call()
        guidance = await call.say("I already paid 50000 last week")
        self.assertNotIn("They have offered", turn_block(guidance))
        self.assertNotIn("would leave", turn_block(guidance))

    async def test_a_paid_claim_is_never_offered_a_payment_link(self) -> None:
        call = Call()
        await call.say("I already paid this")
        guidance = await call.say("I paid by UPI")
        self.assertNotIn("payment link", turn_block(guidance))


class PromiseWindowTests(unittest.IsolatedAsyncioTestCase):
    """A date past the window gets one gentle ask, and then whatever they offer is taken."""

    @staticmethod
    def _far() -> str:
        return (clock().today + timedelta(days=WINDOW + 20)).isoformat()

    async def test_a_far_date_is_asked_about_once_and_then_accepted_as_it_stands(self) -> None:
        call = Call()
        far = await call.say("I can pay 48000 on " + self._far())
        block = turn_block(far)
        self.assertIn("could manage it any earlier", block)
        self.assertIn("do not tell them that date is not allowed", block)
        # Nothing is read back yet: there is no commitment to confirm until they answer.
        self.assertFalse(far.requests_promise_confirmation)
        self.assertIsNone(call.state.pending_promise)
        self.assertTrue(call.state.earlier_date_asked)
        kept = await call.say("No, that is the earliest I can manage")
        # Their date stands, and it is the date that gets read back - not a nearer one, and
        # not a fresh question about how much they can pay.
        self.assertTrue(kept.requests_promise_confirmation)
        assert call.state.pending_promise is not None
        self.assertEqual(
            call.state.pending_promise.due_date, date.fromisoformat(self._far())
        )

    async def test_an_earlier_date_offered_after_the_ask_is_the_one_taken(self) -> None:
        call = Call()
        await call.say("I can pay 48000 on " + self._far())
        soon = (clock().today + timedelta(days=4)).isoformat()
        moved = await call.say("Alright, I can do " + soon + " instead")
        self.assertTrue(moved.requests_promise_confirmation)
        assert call.state.pending_promise is not None
        self.assertEqual(call.state.pending_promise.due_date, date.fromisoformat(soon))

    async def test_a_date_inside_the_window_is_read_back_without_any_haggling(self) -> None:
        call = Call()
        inside = (clock().today + timedelta(days=WINDOW - 2)).isoformat()
        guidance = await call.say("I can pay 48000 on " + inside)
        self.assertTrue(guidance.requests_promise_confirmation)
        self.assertFalse(call.state.earlier_date_asked)
        self.assertNotIn("could manage it any earlier", turn_block(guidance))

    async def test_the_earlier_date_is_asked_for_once_in_a_call_and_never_again(self) -> None:
        call = Call()
        await call.say("I can pay 48000 on " + self._far())
        await call.say("No, that is the earliest I can manage")
        further = (clock().today + timedelta(days=WINDOW + 40)).isoformat()
        again = await call.say("Actually make it " + further)
        # A second push for an earlier date is how a willing payer is talked out of the only
        # date they have.
        self.assertNotIn("could manage it any earlier", turn_block(again))
        self.assertTrue(again.requests_promise_confirmation)


if __name__ == "__main__":
    unittest.main()
