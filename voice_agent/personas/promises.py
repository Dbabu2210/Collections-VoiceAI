"""Two-step payment commitments with explicit amount/date confirmation."""

from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from typing import Optional

from voice_agent.personas.amounts import breakdown, owed_instruction
from voice_agent.personas.models import (
    AccountEvidence,
    Assessment,
    ConversationState,
    Guidance,
    PaymentPromise,
    Topic,
)
from voice_agent.shared.models import utc_now
from voice_agent.shared.numbers import balance_phrase, overdue_phrase, rupees, spoken_date

# After this many asks for a payment, asking again is not persistence, it is the
# thing customers complain about, so the ladder's last step commits to a callback
# and ends the call. Only that step ends it: a turn that is still asking the
# customer something is never the turn to hang up on.
MAX_PAYMENT_ASKS = 3


def _address(evidence: AccountEvidence) -> str:
    """Return how to address this customer, from the record and never from a guess.

    A live call told a customer named Raghu "மேடம், இந்த account seventeen years-ஆ
    overdue-ல இருக்கு", because the instruction here read "address them politely, as
    sir or madam" and the model picked one. The workbook records no gender, so there
    was nothing to pick from: it was a coin toss spoken to a real person.

    An honorific is used only when the record carries one. Otherwise the customer is
    addressed by the name they were greeted with, which is polite in both languages
    and cannot be wrong.
    """
    profile = evidence.customer
    if profile is None:
        return "Address them politely, and use no honorific: the record names nobody. "
    if profile.salutation:
        return "Address them as " + profile.formal_name + ". "
    return (
        "Address them as "
        + profile.spoken_name
        + ", and use no honorific with it: the record does not say which one is right. "
    )


class PromisePolicy:
    """DPD gates eligibility; no amount, deadline, or settlement is invented."""

    def __init__(self, minimum_dpd: int = 1) -> None:
        """Accept a configurable positive DPD threshold for voluntary commitments."""
        if minimum_dpd < 1:
            raise ValueError("Promise-to-pay DPD threshold must be positive")
        self._minimum_dpd = minimum_dpd

    def guide(
        self,
        assessment: Assessment,
        evidence: AccountEvidence,
        state: ConversationState,
        today: date,
        language: str,
    ) -> Optional[Guidance]:
        """Return commitment-specific guidance only for eligible, unpaused conversations."""
        age = state.customer_age
        excluded = {
            Topic.ALREADY_PAID,
            Topic.RETURNED_PAYMENT,
            Topic.SETTLEMENT,
            Topic.FRAUD,
            Topic.COURT_CASE,
            Topic.HARDSHIP,
            Topic.REFUSAL,
            Topic.LOST_PHONE,
            Topic.SUICIDE,
            Topic.ACCOUNT_MISMATCH,
            Topic.TRANSACTION,
            Topic.GOVERNMENT_COMPLAINT,
        }
        if (
            state.collection_paused
            or assessment.needs_clarification
            or assessment.wants_to_end
            or (age is not None and age >= 75)
            or set(assessment.topics) & excluded
            or evidence.dpd is None
            or evidence.dpd < self._minimum_dpd
            or evidence.outstanding_amount is None
            or evidence.outstanding_amount <= 0
        ):
            return None
        if assessment.declines_proposal:
            state.pending_promise = None
            state.proposed_amount = None
            state.proposed_date = None
            state.promise_read_back = False
            return Guidance(
                "The customer declined the proposed commitment. Do not register it. "
                "Acknowledge the response without pressure."
            )
        pending = state.pending_promise
        matches = (
            pending is not None
            and assessment.proposed_amount in (None, pending.amount)
            and assessment.proposed_date in (None, pending.due_date)
        )
        if (
            pending is not None
            and matches
            and state.promise_read_back
            and assessment.confirms_proposal
        ):
            # Evidence may have changed since the proposal: validate again before recording.
            if pending.amount > evidence.outstanding_amount or pending.due_date < today:
                state.promise_read_back = False
                return Guidance(
                    "The records or date changed. Clarify the commitment before recording it."
                )
            state.confirmed_promise = replace(pending, confirmed_at=utc_now())
            state.pending_promise = None
            state.proposed_amount = None
            state.proposed_date = None
            state.promise_read_back = False
            state.disposition = "promise_to_pay_confirmed"
            # Spoken Tamil, not written Tamil. The literary version of this line -
            # "உங்கள் வாக்குறுதியை இந்த அழைப்பின் முடிவுடன் பதிவு செய்கிறேன்" - was
            # answered with "புரியல" on a live call.
            spoken = (
                "சூப்பர், நன்றி! இத நான் note பண்ணிக்கறேன்."
                if language == "ta-IN"
                else "Perfect, thank you! I'll note that down."
            )
            return Guidance(
                "Acknowledge the confirmed commitment. This is not a received payment.",
                spoken_override=spoken if language in {"ta-IN", "en-IN"} else None,
            )
        supplied = assessment.proposed_amount is not None or assessment.proposed_date is not None
        if supplied:
            state.promise_read_back = False
            if assessment.proposed_amount is not None:
                state.proposed_amount = assessment.proposed_amount
            if assessment.proposed_date is not None:
                state.proposed_date = assessment.proposed_date
            amount, due = state.proposed_amount, state.proposed_date
            if amount is None or due is None:
                return Guidance(
                    "Ask for the missing "
                    + ("amount" if amount is None else "date")
                    + " only. Do not register a promise yet."
                )
            if amount > evidence.outstanding_amount or not today <= due <= today + timedelta(
                days=365
            ):
                state.pending_promise = None
                return Guidance(
                    "The proposed amount/date needs clarification. Do not record it "
                    "or change account terms. Ask a neutral clarification."
                )
            state.pending_promise = PaymentPromise(amount, due)
            # What is left after the part payment, said before the question so the
            # customer confirms knowing it, and computed here rather than by the model.
            balance = breakdown(evidence)
            remaining = balance.remaining_after(amount) if balance is not None else Decimal("0")
            prefix = ""
            # Under a rupee is noise: "that would leave zero point four zero rupees"
            # is a worse sentence than saying nothing, and the offer is effectively full.
            if remaining >= 1:
                prefix = (
                    "அப்புறம் " + rupees(remaining) + " பாக்கி இருக்கும். "
                    if language == "ta-IN"
                    else "That would leave " + rupees(remaining) + " outstanding. "
                )
            # Figures as words, in both languages. "50000 rupees by 2026-09-21" is a
            # database row read aloud; English number words inside a Tamil sentence are
            # how the customer says them back.
            spoken = prefix + (
                "நீங்க " + rupees(amount) + " " + spoken_date(due) + "-க்குள்ள கட்டுவீங்க, சரியா?"
                if language == "ta-IN"
                else "So that's "
                + rupees(amount)
                + " by "
                + spoken_date(due)
                + ". Can you confirm that?"
            )
            return Guidance(
                "Read back BOTH the proposed amount "
                + str(amount)
                + " INR and date "
                + due.isoformat()
                + ", and ask for explicit confirmation. Do not register yet.",
                requests_promise_confirmation=True,
                spoken_override=spoken if language in {"ta-IN", "en-IN"} else None,
            )
        if Topic.PROMISE_TO_PAY in assessment.topics:
            return Guidance(
                "Ask what amount they can voluntarily commit to, then ask the date. "
                "Do not invent either value or record a promise without read-back confirmation."
            )
        if not state.confirmed_promise and set(assessment.topics) <= {Topic.GENERAL}:
            return self._nudge(evidence, state, language)
        return None

    def _nudge(
        self, evidence: AccountEvidence, state: ConversationState, language: str
    ) -> Guidance:
        """Return the next step of the ask, which is never the last one again.

        A recorded call asked "இப்போதைக்கு எவ்வளவு கட்ட முடியும்?" on four consecutive
        turns, word for word, because every turn produced the same instruction. The
        customer had answered something different each time and heard the same
        sentence back, which is the moment a call stops sounding like a person.

        So the ask escalates instead of repeating. First it is a plain question, and
        the first thing said is what is owed: a live call opened with "இப்போதைக்கு
        உங்களால எவ்வளவு amount கட்ட முடியும்?" before naming a single figure, and the
        customer answered "balance சொன்னா தானே தெரியும்" - tell me the balance and
        then I will know. Asking somebody to name a payment against a number they have
        never been told is the question that cannot be answered.

        Second, they have already declined to answer it once, so the turn stops asking
        the same thing and gives them what they are still missing - how long this has
        been outstanding, and how much if the first ask never got to say it - and then
        a choice rather than the same open question. Third, it stops asking about
        money at all.
        """
        state.payment_asks += 1
        if state.payment_asks >= MAX_PAYMENT_ASKS:
            return Guidance(
                "You have asked twice and they have not committed to anything, so stop "
                "asking. Do not mention the balance again and do not ask for an amount or a "
                "date. Say briefly that a colleague will call them back on a working day, "
                "thank them, and close.",
                terminal=True,
            )
        balance = breakdown(evidence)
        if state.payment_asks == 1:
            if balance is None or state.amount_explained:
                return Guidance(
                    "Ask, once, what amount they could manage. Ask it as your own question "
                    "in your own words, and only after acknowledging what they actually said."
                )
            # Said before the question, not after it, and marked here so no later
            # turn is told to give the same breakdown a second time.
            state.amount_explained = True
            return Guidance(
                "They have not been told what is owed yet, and you may not ask anyone "
                "to name a payment against a figure they have never heard. "
                + owed_instruction(balance, language)
                + " Only then ask, once, what part of it they could manage."
            )
        context = ""
        if evidence.dpd is not None:
            context = "the account is " + overdue_phrase(evidence.dpd) + " past due"
        if balance is not None and not state.amount_explained:
            state.amount_explained = True
            context += (" with " if context else "there is ") + balance_phrase(
                balance.outstanding, language
            )
        return Guidance(
            "They have not named an amount. Do not ask the same question again - "
            "asking it twice in the same words is what makes a call sound automated. "
            + _address(evidence)
            + "Say once that "
            + (context or "this has been outstanding for a while")
            + ", and then give them a choice instead of an open question: a part "
            "payment of their own choosing, or a date later this month. Which of the "
            "two suits them better is the only question in this turn."
        )
