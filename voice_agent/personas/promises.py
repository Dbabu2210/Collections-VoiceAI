"""Two-step payment commitments with explicit amount/date confirmation."""

from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from typing import Optional, Tuple

from voice_agent.personas.amounts import breakdown, owed_instruction
from voice_agent.personas.callbacks import ask as ask_for_callback, give_up as close_callback
from voice_agent.personas.models import (
    AccountEvidence,
    Assessment,
    ConversationState,
    Guidance,
    PaymentPromise,
    Topic,
)
from voice_agent.personas.spoken import PROMISE_NOTED_CLOSE
from voice_agent.shared.models import utc_now
from voice_agent.shared.numbers import (
    balance_phrase,
    in_words,
    overdue_phrase,
    rupees,
    spoken_date,
)

# After this many asks for a payment, asking again is not persistence, it is the
# thing customers complain about, so the ladder's last step commits to a callback
# and ends the call. Only that step ends it: a turn that is still asking the
# customer something is never the turn to hang up on.
MAX_PAYMENT_ASKS = 3

# Said to the model in place of the CIBIL point, once the call has already made it.
CIBIL_ALREADY_SAID = "Their CIBIL score has already come up on this call, so do not mention it again."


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


def _span_words(span: Optional[Tuple[int, str]]) -> str:
    """Return a span as it is said - "ten days", "one month" - or nothing for a named date."""
    return (in_words(span[0]) + " " + span[1] + ("s" if span[0] != 1 else "")) if span else ""


def _read_back(
    amount: Decimal, due: date, span: Optional[Tuple[int, str]], language: str
) -> str:
    """Return the amount-and-date question, naming the span the date was said as.

    "September twenty-fourth" on its own was heard as a date the agent had made up:
    the customer had said "10 நாள்". Said with its span - "ten days-ல, அதாவது
    September twenty-fourth-க்குள்ள" - it is plainly their own date, worked out.
    """
    when = spoken_date(due)
    said = _span_words(span)
    if language == "ta-IN":
        if said:
            return (
                said + "-ல, அதாவது " + when + "-க்குள்ள, " + rupees(amount) + " கட்டுவீங்க, சரியா?"
            )
        return "நீங்க " + rupees(amount) + " " + when + "-க்குள்ள கட்டுவீங்க, சரியா?"
    return (
        "So that's "
        + rupees(amount)
        + (" in " + said + "," if said else "")
        + " by "
        + when
        + ". Can you confirm that?"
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
            Topic.THIRD_PARTY,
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
            state.proposed_date = None
            state.proposed_span = None
            state.promise_read_back = False
            # A live call read back "September twenty-fourth", the customer said they had
            # never named that date, and the whole promise went - the ten thousand rupees
            # they had offered included. Only what they objected to is dropped.
            if assessment.declines_amount or state.proposed_amount is None:
                state.proposed_amount = None
                return Guidance(
                    "The customer declined the proposed commitment. Do not register it. "
                    "Acknowledge the response without pressure."
                )
            return Guidance(
                "They did not agree to that date. Keep their offer of "
                + rupees(state.proposed_amount)
                + ". Apologize briefly for getting the date wrong, never say you suggested "
                "it, and ask which date they can pay it by. Do not suggest a date yourself."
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
            # A yes that also asks something is not answered with a fixed line. A live call
            # heard "ஆமாம் sir, I think அது பண்ண முடியும்னு நினைக்கிறேன். அப்படி
            # பண்ணலைன்னா என்ன sir ஆகும்?" - yes, and what happens if I don't - and replied
            # "Perfect, thank you! I'll note that down" before hanging up on the question.
            # The promise still stands and the call still ends; the model says it, having
            # answered first.
            if Topic.CUSTOMER_QUESTION in assessment.topics:
                # Named here because a terminal turn withholds the evidence figures.
                return Guidance(
                    "They confirmed "
                    + rupees(pending.amount)
                    + " by "
                    + spoken_date(pending.due_date)
                    + ", and it is recorded. After answering them, acknowledge that commitment "
                    "in those words. This is not a received payment.",
                    terminal=True,
                )
            # Spoken Tamil, not written Tamil. The literary version of this line -
            # "உங்கள் வாக்குறுதியை இந்த அழைப்பின் முடிவுடன் பதிவு செய்கிறேன்" - was
            # answered with "புரியல" on a live call.
            spoken = (
                "சூப்பர், நன்றி! இத நான் note பண்ணிக்கறேன்."
                if language == "ta-IN"
                else "Perfect, thank you! I'll note that down."
            )
            # Terminal, with the close spoken after a moment of noting it down. The promise
            # is what the call was for; a live call that carried on past it said "note
            # பண்ணிக்கிட்டேன்" three times, asked whether they needed any other help, and
            # never hung up.
            return Guidance(
                "Acknowledge the confirmed commitment. This is not a received payment.",
                terminal=True,
                spoken_override=spoken if language in {"ta-IN", "en-IN"} else None,
                then_note=PROMISE_NOTED_CLOSE.get(language),
            )
        supplied = assessment.proposed_amount is not None or assessment.proposed_date is not None
        if supplied:
            state.promise_read_back = False
            if assessment.proposed_amount is not None:
                state.proposed_amount = assessment.proposed_amount
            if assessment.proposed_date is not None:
                state.proposed_date = assessment.proposed_date
                state.proposed_span = (
                    (assessment.date_span_count, assessment.date_span_unit)
                    if assessment.date_span_count and assessment.date_span_unit
                    else None
                )
            amount, due = state.proposed_amount, state.proposed_date
            offered = assessment.proposed_amount
            balance = breakdown(evidence)
            if (
                offered is not None
                and not state.full_amount_pushed
                and balance is not None
                and offered <= balance.outstanding
                and balance.remaining_after(offered) >= 1
            ):
                # Once per call, before any read-back: see `_push_for_full`.
                state.full_amount_pushed = True
                state.awaiting_full_answer = True
                state.pending_promise = None
                return Guidance(self._push_for_full(evidence, state, offered, due, language))
            if amount is None and due is not None:
                # A date on its own - "ஒரு 1 month ஆகும்" - is half a promise. The other half
                # is asked for against that date, said back with the span it was said as, so
                # the customer hears their own month and not a date the agent picked.
                said = _span_words(state.proposed_span)
                return Guidance(
                    "They said they can pay by "
                    + spoken_date(due)
                    + (" - in " + said + " -" if said else "")
                    + " but not how much. Say that date back in those words and ask how much "
                    "they can pay by then. Do not suggest an amount, and do not register a "
                    "promise yet."
                )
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
            if not state.asks_reset:
                # Once per call. A customer who has named an amount and a date is
                # negotiating, and asks spent before it - a filler, a reply they talked
                # over - must not end the call on their next hesitation. Only once, so a
                # customer who keeps offering and stalling is still bounded.
                state.payment_asks = 0
                state.asks_reset = True
            # What is left after the part payment, said before the question so the
            # customer confirms knowing it, and computed here rather than by the model.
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
            spoken = prefix + _read_back(amount, due, state.proposed_span, language)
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
            # "Okay" or "So" on its own answers nothing, so it is not an unanswered ask.
            # The first turn still gets the first ask: "Okay" there confirms who they are.
            if assessment.filler_only and state.payment_asks >= 1:
                return None
            return self._nudge(evidence, state, language)
        return None

    @staticmethod
    def _push_for_full(
        evidence: AccountEvidence,
        state: ConversationState,
        offered: Decimal,
        due: Optional[date],
        language: str,
    ) -> str:
        """Return the one push for the whole balance that a part offer gets.

        A recorded call answered "கட்ட முடியாது" with "பரவாயில்ல" - that's fine - and the
        brief is the opposite: collect as much as the customer can pay. So a part offer
        is not read back at once. The customer hears, once, that the account is already
        overdue and that it is affecting their CIBIL score, and is asked whether they can
        pay it in full. A customer who keeps to their amount is read that amount back on
        the next turn: this asks for more, it never refuses what they offered.
        """
        period = ""
        if evidence.dpd is not None and not state.dpd_stated:
            state.dpd_stated = True
            period = " for " + overdue_phrase(evidence.dpd)
        # Once a call: a refusal or a request for more time may already have made the point.
        cibil, guard = " and that this is affecting their CIBIL score,", ""
        if state.cibil_stated:
            cibil, guard = ",", " " + CIBIL_ALREADY_SAID
        state.cibil_stated = True
        fine = '"பரவாயில்ல"' if language == "ta-IN" else '"that\'s okay" or "no problem"'
        return (
            "They offered "
            + rupees(offered)
            + (" by " + spoken_date(due) if due is not None else "")
            + ". Do not accept it yet, and never tell them that amount is fine - no "
            + fine
            + ". Say once, plainly, that the account is already overdue"
            + period
            + cibil
            + " so paying the full amount is better for them. Then ask whether they can pay "
            "the full amount"
            + (" by that date" if due is not None else "")
            + ". Do not repeat the balance figure, do not suggest a date, and never make it a "
            "threat."
            + guard
        )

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

        Second, they have already declined to answer it once, so the turn gives them
        what they are still missing - that the money is already overdue, and for how
        long - and asks how much they can pay now, without saying a figure again: a
        recorded call read the balance and its split out twice, and the customer heard
        a list of numbers rather than a question. Third, it stops asking about money and
        asks when a colleague may call back; the turn after that closes the call.
        """
        pending = state.pending_promise
        if pending is not None and state.promise_read_back and not state.readback_reminded:
            # Their own offer is waiting for a yes, so the first reply that is neither -
            # "I'll see" - spends no ask; spending it could close the call on a read-back
            # nobody had answered. Once per call, so a customer who never answers still ends.
            state.readback_reminded = True
        else:
            state.payment_asks += 1
            if state.payment_asks >= MAX_PAYMENT_ASKS:
                state.disposition = "callback_requested"
                if not state.callback_asks:
                    # The call ends on a promise or on a callback somebody can place, so
                    # before it closes it asks when a colleague may call, and the answer is
                    # arranged in fixed lines by `callbacks.py`.
                    return Guidance(
                        "They have not committed to anything, so the call asks when a "
                        "colleague may call them back.",
                        spoken_override=ask_for_callback(state, language),
                    )
                return Guidance(
                    "They have not committed to anything, and a callback was asked about "
                    "already. The call closes without naming a day.",
                    terminal=True,
                    spoken_override=close_callback(state, language),
                )
        if pending is not None and state.promise_read_back:
            # Read back and not yet answered: "And I can then make a payment" is not a
            # yes, and asking for a date they have just given would undo the read-back.
            return Guidance(
                "You read back "
                + rupees(pending.amount)
                + " by "
                + spoken_date(pending.due_date)
                + " and they have not said yes or no. Ask them once, plainly, whether that "
                "is right. Do not change the amount or the date, and do not suggest another."
            )
        if state.proposed_amount is not None and state.proposed_date is not None:
            # Both are theirs, and the one push for the full amount has been made. They
            # answered neither yes to it nor no, so it is put once more as a choice.
            state.awaiting_full_answer = True
            return Guidance(
                "They offered "
                + rupees(state.proposed_amount)
                + " by "
                + spoken_date(state.proposed_date)
                + " and have not said whether they can pay the full amount by then. Ask "
                "once which it will be, the full amount or their own amount by that date. "
                "Do not repeat the balance, and do not suggest another date."
            )
        if state.proposed_amount is not None:
            # They named an amount and no date. Asking for their date is the next step;
            # proposing one is how a live call read back a date nobody had said.
            return Guidance(
                "They offered "
                + rupees(state.proposed_amount)
                + " but have not said by when. Ask which date they can pay it by, in their "
                "own words. Do not suggest a date, and do not repeat the balance."
            )
        balance = breakdown(evidence)
        if state.payment_asks == 1:
            if balance is None or state.amount_explained:
                return Guidance(
                    "Ask, once, how much they could pay. Ask it as your own question "
                    "in your own words, and only after acknowledging what they actually said."
                )
            # Said before the question, not after it, and marked here so no later
            # turn is told to give the same breakdown a second time.
            state.amount_explained = True
            return Guidance(
                "They have not been told what is owed yet, and you may not ask anyone "
                "to name a payment against a figure they have never heard. "
                + owed_instruction(balance, language)
                + " Only then ask, once, how much of it they could pay."
            )
        said = "it is already overdue"
        if evidence.dpd is not None and not state.dpd_stated:
            state.dpd_stated = True
            said = "the account is already overdue for " + overdue_phrase(evidence.dpd)
        figures = "Say no rupee figure. "
        if balance is not None and not state.amount_explained:
            state.amount_explained = True
            said += ", with " + balance_phrase(balance.outstanding, language)
            figures = ""
        example = (
            '"ஏற்கனவே overdue ஆயிடுச்சு, இப்போ எவ்வளவு கட்ட முடியும்?"'
            if language == "ta-IN"
            else '"It\'s already overdue, so how much can you pay now?"'
        )
        return Guidance(
            "They have not named an amount. "
            + _address(evidence)
            + figures
            + "Say plainly that "
            + said
            + ", and ask how much they can pay now, the way "
            + example
            + " says it. That is the only question in this turn."
        )
