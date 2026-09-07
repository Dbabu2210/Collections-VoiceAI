"""Two-step payment commitments with explicit amount/date confirmation."""

from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from typing import Optional

from voice_agent.personas.amounts import breakdown
from voice_agent.personas.models import (
    AccountEvidence,
    Assessment,
    ConversationState,
    Guidance,
    PaymentPromise,
    Topic,
)
from voice_agent.shared.models import utc_now
from voice_agent.shared.numbers import rupees, spoken_date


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
            return Guidance(
                "The configured DPD threshold makes this account eligible for a voluntary "
                "promise-to-pay conversation. Listen first and ask if they would like "
                "to agree an affordable amount and date, one question at a time."
            )
        return None
