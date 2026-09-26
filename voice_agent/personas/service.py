"""Deterministic state gates choose what may happen; the prompt says how to say it.

Scenario wording lives in `prompts_new`, one prompt per reply language. This module
keeps only the decisions that must not depend on model output: the crisis latch, the
verification and dispute pauses, senior-customer limits, terminal turns, the promise
policy, and the per-turn audit trail.
"""

import json
import re
from dataclasses import replace
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Set

from voice_agent.personas.actions import ActionGate
from voice_agent.personas.amounts import Balance, breakdown, owed_instruction
from voice_agent.personas.assessment import (
    TurnAnalyzer,
    affirms,
    asks_for_time,
    declines_identity,
    dispute_nature,
    handing_over,
    holds_offer,
    means_to_pay,
    mentions_a_call,
    mentions_paying,
    offers_full,
    presence_only,
    says_no,
    visit_mode,
    withholds_detail,
)
from voice_agent.personas.callbacks import (
    CallbackPolicy,
    ask as ask_for_callback,
    begin as begin_callback,
    give_up as close_callback,
    read_slot,
    stand_down,
    wants_to_talk_now,
)
from voice_agent.personas.evidence import EvidenceStore
from voice_agent.personas.models import (
    AccountEvidence,
    Assessment,
    Claim,
    ConversationState,
    DecisionAudit,
    Guidance,
    PaymentStatus,
    Topic,
)
from voice_agent.personas.promises import CIBIL_ALREADY_SAID, PromisePolicy
from voice_agent.personas.prompts_new import collections_prompt
from voice_agent.personas.scheduling import clock
from voice_agent.personas.spoken import (
    ABUSE_CLOSE,
    AGENT_NAME,
    CIBIL_REMINDER,
    HOLDER_ASK,
    HOLDER_WAIT,
    HOLDER_WHEN,
    PROMISE_NOTED_CLOSE,
    WRONG_NUMBER_CLOSE,
    holder_line,
    is_check_in,
    opening_line,
)
from voice_agent.shared.language import language_name, select_language
from voice_agent.shared.models import CallSession, Role
from voice_agent.shared.pronunciation import for_speech
from voice_agent.shared.numbers import (
    balance_phrase,
    overdue_phrase,
    spoken_date,
    spoken_rupees,
)

# Past this many days overdue the figure is worth stating once during a deflection.
# It is a disclosure threshold, not a collection tactic: below it the number adds
# nothing the customer does not already know.
LONG_OVERDUE_DAYS = 90

_QUESTION = re.compile(r"[^.!?…]*\?")


def last_question(session: CallSession) -> str:
    """Return the question the agent's own previous turn ended on, if it asked one.

    A recorded call asked the same question four turns running, in identical words,
    while the customer answered something different each time. The prompt already
    forbids that and the model did it anyway, because a rule about repetition is
    abstract and the sentence it is about is not. Handing the sentence back is what
    makes the rule enforceable.

    This is the agent's own text, never the customer's, so it is safe to quote into
    the instructions.
    """
    for message in reversed(session.messages):
        if message.role is Role.ASSISTANT:
            if is_check_in(message.content):
                # "Are you still on the call?" is not the question they still owe an
                # answer to; the one asked before the silence is.
                continue
            asked = _QUESTION.findall(message.content)
            return asked[-1].strip() if asked else ""
    return ""


def times_said(session: CallSession, line: str) -> int:
    """Return how many times the agent has actually said this fixed line on this call.

    Asked of the transcript, never of a flag set when the line was chosen: two to four
    replies a call are talked over, and a reply that was talked over never reaches the
    transcript. The line is compared as it was stored, after `for_speech`.
    """
    said = for_speech(line, session.language)
    return sum(
        1 for message in session.messages if message.role is Role.ASSISTANT and message.content == said
    )


# Nothing about their credit is raised on top of any of these: each has its own handling,
# and a CIBIL reminder beside a hardship, a refusal or a disputed payment is pressure.
_NO_CIBIL_REMINDER = frozenset(
    {
        Topic.REFUSAL,
        Topic.HARDSHIP,
        Topic.HELPLESSNESS,
        Topic.TECHNICAL_BOUNCE,
        Topic.MANDATE_ISSUE,
        Topic.CASH_CLAIM,
        Topic.CHARGE_WAIVER,
        Topic.DISPUTE,
        Topic.RESTRUCTURE_REQUEST,
        Topic.SUSPECTS_SCAM,
        Topic.FRUSTRATION,
        Topic.ALREADY_PAID,
        Topic.TRANSACTION,
        Topic.RETURNED_PAYMENT,
        Topic.SETTLEMENT,
        Topic.FRAUD,
        Topic.COURT_CASE,
        Topic.GOVERNMENT_COMPLAINT,
        Topic.LOST_PHONE,
        Topic.WRONG_PERSON,
        Topic.ABUSE,
        Topic.SUICIDE,
        Topic.ACCOUNT_MISMATCH,
        Topic.THIRD_PARTY,
    }
)
# A payment date further off than this is asking for time, however it was said.
FAR_PAYMENT_DATE = timedelta(days=7)


def cibil_reminder_due(
    state: ConversationState,
    evidence: AccountEvidence,
    assessment: Assessment,
    topics: Set[Topic],
    said_now: str,
    today: date,
) -> bool:
    """Return whether this turn is the one to remind them, once, about their CIBIL score.

    A customer who means to pay and asks for more time - "கொஞ்சம் arrange பண்ணனும்", "give
    me some time, I'll pay after my salary", "ஒரு 1 month-ல கட்டுறேன்" - is told once,
    politely, that the overdue is affecting their CIBIL score and that paying soon helps.
    Somebody who only says "not now" has not said they will pay and hears nothing about it,
    and nor does a turn `_NO_CIBIL_REMINDER` covers. Once it has come up by any route, it
    is never raised again.
    """
    age = state.customer_age
    if (
        state.cibil_stated
        or state.collection_paused
        or state.crisis_active
        or state.third_party
        or state.confirmed_promise is not None
        or not evidence.dpd
        or (age is not None and age >= 75)
        or topics & _NO_CIBIL_REMINDER
    ):
        return False
    due = assessment.proposed_date
    asking = (
        Topic.DELAY_REQUEST in topics
        or asks_for_time(said_now)
        or (due is not None and due > today + FAR_PAYMENT_DATE)
    )
    willing = means_to_pay(said_now) or due is not None or assessment.proposed_amount is not None
    return asking and willing


# What a reply spends, put back as it stood when the reply never reached the caller.
_SPENT = (
    "payment_asks",
    "refusals",
    "delay_requests",
    "amount_explained",
    "dpd_stated",
    "opening_repeats",
    "cibil_stated",
    "claim_asks",
    "link_offered",
    "earlier_date_asked",
    "full_tries",
    "hardship_loops",
    "hardship_noes",
    "partial_fallback",
    "dispute_asked",
)


def previous_reply_heard(session: CallSession) -> bool:
    """Return whether the reply to the caller's previous turn reached the transcript.

    A recorded call's greeting and the two replies after it were all talked over, and each
    of those turns still spent an ask for money, so the first line the customer heard was
    the ladder's last step: a callback. Asked of the transcript, as `times_said` is: a
    reply that was talked over is never stored, and a check-in is not that reply.
    """
    turns = [index for index, message in enumerate(session.messages) if message.role is Role.USER]
    if len(turns) < 2:
        return True
    return any(
        message.role is Role.ASSISTANT and not is_check_in(message.content)
        for message in session.messages[turns[-2] + 1 : turns[-1]]
    )


def reread(
    assessment: Assessment,
    state: ConversationState,
    balance: Optional[Balance],
    text: str,
    answering_full: bool,
    callback: bool = False,
) -> Assessment:
    """Return the assessment with what the call so far says the customer's words meant.

    The analyzer reads one turn and cannot see where the call is. Three readings depend
    on it. In reply to the question about the full amount, "அவ்வளவு தான்" keeps the
    amount already offered, and "full-ஆ கட்டுறேன்" - or a plain yes - offers the whole
    balance, which they then hear read back before anything is recorded. A turn that
    offers an amount is not a refusal, whatever else it says: "full-ஆ கட்ட முடியாது,
    5000 தான்" is an offer, and left as a refusal it would never be read back, because
    the promise policy stands aside for one. And a day said about a callback is never a
    payment date: a recorded call read "10 நாள் கழிச்சு கூப்பிடுங்க" as both.
    """
    update: Dict[str, Any] = {}
    waiting = (
        answering_full
        and state.proposed_amount is not None
        and state.pending_promise is None
        and assessment.proposed_amount is None
        and not assessment.declines_proposal
    )
    if waiting and balance is not None and offers_full(text):
        update["proposed_amount"] = balance.full_payment
    elif waiting and holds_offer(text):
        update["proposed_amount"] = state.proposed_amount
    elif waiting and balance is not None and affirms(text):
        # A recorded call answered "ஆமாம் sir, I think அது பண்ண முடியும்னு நினைக்கிறேன்".
        update["proposed_amount"] = balance.full_payment
    if update.get("proposed_amount", assessment.proposed_amount) is not None:
        update["topics"] = [topic for topic in assessment.topics if topic is not Topic.REFUSAL]
    elif callback:
        update["topics"] = [
            topic for topic in assessment.topics if topic is not Topic.PROMISE_TO_PAY
        ]
        update.update(proposed_date=None, date_span_count=None, date_span_unit=None)
    # Topics the new signals supersede, dropped so one turn reaches one handling. The chain
    # below is ordered and would route these correctly on its own, but `PromisePolicy` reads
    # the topics itself and stands aside for a returned payment or a settlement - so leaving
    # either in place routes the turn right and still silences the payment ask, which is the
    # one thing a technical bounce and a charge waiver must not do.
    current = update.get("topics", assessment.topics)
    superseded: Set[Topic] = set()
    if Topic.TECHNICAL_BOUNCE in current or Topic.MANDATE_ISSUE in current:
        superseded |= {Topic.RETURNED_PAYMENT, Topic.TRANSACTION}
    if Topic.CHARGE_WAIVER in current:
        superseded.add(Topic.SETTLEMENT)
    # "I gave the cash to your agent" is a claim about the past, never a visit to arrange.
    if Topic.CASH_CLAIM in current or Topic.ALREADY_PAID in current:
        superseded.add(Topic.PAY_IN_PERSON)
    # "These charges are wrong, remove them" says the charge should never have been there:
    # a dispute, taken down for an executive, not a waiver request or a settlement.
    if Topic.DISPUTE in current:
        superseded |= {Topic.CHARGE_WAIVER, Topic.SETTLEMENT}
    # "Fraud number" is the call suspected, not fraud on the account.
    if Topic.SUSPECTS_SCAM in current:
        superseded.add(Topic.FRAUD)
    if superseded:
        update["topics"] = [topic for topic in current if topic not in superseded]
    return assessment.model_copy(update=update) if update else assessment


# The claim topics, and which claim each one is taken down as. A cash claim is read first
# because "I gave it to your agent" matches ALREADY_PAID too, and the two go to different
# people: one to whoever reconciles the bank record, one to whoever checks the agent.
_CLAIM_TOPICS = (
    (Topic.CASH_CLAIM, "cash_claim"),
    (Topic.ALREADY_PAID, "claims_paid"),
    (Topic.TRANSACTION, "claims_paid"),
    (Topic.RETURNED_PAYMENT, "claims_paid"),
)
# What each claim is asked for, one per turn, in this order. Three questions fired at
# somebody who has just said they paid reads as an interrogation, and the prompt allows one
# question a turn anyway, so the order is the schedule.
_CLAIM_DETAILS = {
    "claims_paid": (
        "what date they paid",
        "how they paid - bank transfer, the app, UPI, cash at a branch",
        "the payment reference, and that a masked or partial one is fine",
    ),
    "cash_claim": (
        "who took the cash",
        "what date they handed it over",
        "what receipt or acknowledgement they were given for it",
    ),
}
# Said on the turn a claim stops being asked about. Neither promises an outcome, and
# neither says the payment is missing: absence from a supplied snapshot is not proof.
_CLAIM_LEAD = {
    "claims_paid": (
        "They say a payment was already made. Take that at face value on this call: do not "
        "dispute it, do not tell them it is missing, and do not ask them to pay again."
    ),
    "cash_claim": (
        "They say they handed cash to somebody collecting for the bank. Take that at face "
        "value: do not dispute it, do not suggest it was never passed on, and do not ask "
        "them to pay again."
    ),
}
_CLAIM_CLOSE = {
    "claims_paid": (
        "You have what they can tell you. Thank them, say once that the payment will be "
        "checked against the bank record and that a colleague will confirm it, and end the "
        "call. Never say the payment is missing, was not received, or does not exist, and "
        "do not ask them to pay again."
    ),
    "cash_claim": (
        "You have what they can tell you. Thank them, say once that it will be checked with "
        "the agent and confirmed back to them, and end the call. Do not dispute it, do not "
        "suggest the agent kept it, and do not ask them to pay again."
    ),
}


# What takes a latched visit out of its tree: the customer has moved on to something else.
_LEAVES_THE_TREE = frozenset(
    {
        Topic.REFUSAL,
        Topic.HARDSHIP,
        Topic.DELAY_REQUEST,
        Topic.RESTRUCTURE_REQUEST,
        Topic.DISPUTE,
        Topic.FRUSTRATION,
    }
)
# The topics a commitment inside the hardship loop replaces.
_HARDSHIP_FAMILY = frozenset(
    {Topic.HARDSHIP, Topic.REFUSAL, Topic.DELAY_REQUEST, Topic.HELPLESSNESS}
)


def claim_kind(topics: Set[Topic]) -> str:
    """Return which claim this turn's topics amount to, or "" for none of them."""
    for topic, kind in _CLAIM_TOPICS:
        if topic in topics:
            return kind
    return ""


def record_claim(state: ConversationState, kind: str, detail: str) -> None:
    """Add what the customer said to this call's claim of that kind, one record per kind.

    Each turn adds a line rather than a new record, so whoever picks the account up reads
    the answers in the order they were given instead of reassembling them from separate
    rows. A claim is never a finding: this stores what was said, not whether it is true.
    """
    detail = detail.strip()
    for index, claim in enumerate(state.claims):
        if claim.kind == kind:
            if detail and detail not in claim.detail:
                state.claims[index] = replace(claim, detail=claim.detail + " | " + detail)
            return
    state.claims.append(Claim(kind, detail))


def claim_turn(state: ConversationState, kind: str, said_now: str) -> str:
    """Take down one more detail of a claim; return "" once there is nothing left to ask.

    An empty return is the turn that closes the call. The asking stops the moment a reply
    brings nothing back - "I don't remember", a filler - because a customer who cannot find
    a three-week-old reference is the ordinary case and not a suspect, and because the one
    thing this call must never do is tell somebody who paid that they did not.
    """
    record_claim(state, kind, said_now)
    spent = state.claim_asks
    state.claim_asks += 1
    if spent and withholds_detail(said_now):
        return ""
    detail = _CLAIM_DETAILS[kind][spent] if spent < len(_CLAIM_DETAILS[kind]) else ""
    if not detail:
        return ""
    return (
        _CLAIM_LEAD[kind]
        + " Ask only for "
        + detail
        + ", in one short question, and nothing else."
    )


def close_with_a_callback() -> str:
    """Return the instruction that ends a call by saying a colleague will call back.

    Used wherever the customer has been asked enough: a further question is what
    turns a deferral into a complaint. No day is named, because nothing was booked, and
    a day said here is a promise nobody recorded. No transfer capability exists, so this
    never promises one on this call.
    """
    return (
        "Stop asking. Apologize once, briefly, for taking their time, say that a "
        "colleague will call them back during working hours, thank them, and end. Do not "
        "name a day or a time, do not ask another question, do not offer further help, do "
        "not mention the balance, and never say you are transferring the call or that "
        "they should stay on the line."
    )


class PersonaService:
    """Apply handling gates to one call and return a constrained reply plan."""

    def __init__(
        self,
        analyzer: TurnAnalyzer,
        evidence: EvidenceStore,
        minimum_promise_dpd: int = 1,
        max_ptp_window: int = 10,
        agent_name: str = AGENT_NAME,
    ) -> None:
        """Accept an analyzer, evidence, and the agent's name; validate the DPD threshold."""
        self._analyzer = analyzer
        self._evidence = evidence
        self._agent_name = agent_name
        if minimum_promise_dpd < 1:
            raise ValueError("Promise-to-pay eligibility requires a positive DPD threshold")
        self._promises = PromisePolicy(minimum_promise_dpd, max_ptp_window)
        self._window = max_ptp_window
        self._callbacks = CallbackPolicy()

    def actions(self, session: CallSession) -> ActionGate:
        """Return a gate bound to this call; never reuse one across calls."""
        return ActionGate(session)

    async def guide(self, session: CallSession) -> Guidance:
        """Analyze the latest turn, refresh evidence, and return a constrained reply plan.

        Returns:
            Guidance: Spoken-response instructions and whether to end after replying.
        """
        # Read once per turn: every date phrase in this turn resolves against the same
        # instant, so the prompt and the promise policy cannot disagree about "today".
        wall_clock = clock()
        today = wall_clock.today
        state = session.conversation
        if state.unheard_restore and not previous_reply_heard(session):
            # Nothing the last reply asked or said reached them, so none of it is spent.
            for spent, value in state.unheard_restore.items():
                setattr(state, spent, value)
        state.unheard_restore = {spent: getattr(state, spent) for spent in _SPENT}
        # Only said they are there, in answer to a check-in.
        present = False
        if state.presence_check:
            state.presence_check = False
            latest = session.messages[-1] if session.messages else None
            present = (
                latest is not None
                and latest.role is Role.USER
                and presence_only(latest.content)
            )
            # Never to somebody answering for the customer: the question before the
            # silence may be the one about the money.
            asked = last_question(session) if present and not state.third_party else ""
            if asked:
                # "ஆமா, இருக்கேன்" answers "are you still on the call?", not the question
                # before it. Read by the analyzer, a bare "ஆமா" after a pending read-back
                # would record a promise nobody made, so the question is put again,
                # word for word, and nothing else about the call moves on this turn.
                return Guidance(
                    collections_prompt(session.language),
                    spoken_override=("சரி. " if session.language == "ta-IN" else "Okay. ")
                    + asked,
                )
        assessment = await self._analyzer.analyze(
            session.messages[-8:], today, session.conversation.promise_read_back
        )
        evidence = await self._evidence.get(session.request.account_id)
        if evidence.account_id != session.request.account_id:
            raise ValueError("Evidence adapter returned another account")
        last = session.messages[-1] if session.messages else None
        said_now = last.content if last is not None and last.role is Role.USER else ""
        # The arithmetic is done here, not by the model. A wrong balance spoken to a
        # customer is a compliance problem, so the figures are computed and quoted.
        balance = breakdown(evidence)
        # "Say the balance once" is a rule about what the customer has heard, and the
        # flag only knew about the turns where the instruction below fired. On a live
        # call the model read the figure out of the evidence block on its own first
        # turn, the flag stayed false, and two turns later this told it to give the
        # whole breakdown again - which it did, in almost the same words. So the
        # transcript is what decides: if the figure has been said, it has been said.
        if balance is not None and not state.amount_explained:
            said = spoken_rupees(balance.outstanding)
            state.amount_explained = any(
                message.role is Role.ASSISTANT and said in message.content
                for message in session.messages
            )
        # Only the reply straight after the full-amount question answers it: a "no" three
        # turns later is about something else.
        answering_full = state.awaiting_full_answer
        state.awaiting_full_answer = False
        slot = read_slot(said_now, wall_clock.now)
        # An amount, or a date said as the day they will pay, is a negotiation, and it
        # takes over from a callback being arranged: a recorded call answered the callback
        # question with "10, 12 days" and went on to offer twenty-five thousand rupees.
        # Fed up with the calls and naming the day they can pay by, that day is a payment
        # date whatever else the turn says about being called.
        offering = assessment.proposed_amount is not None or (
            assessment.proposed_date is not None
            and mentions_paying(said_now)
            and (not mentions_a_call(said_now) or Topic.FRUSTRATION in assessment.topics)
        )
        if state.arranging_callback and offering:
            stand_down(state)
        # "No, no, you can talk to me": the callback being arranged is not wanted, and the
        # call goes on with the account. Somebody answering for the customer is never told
        # about the account, so for them the arrangement stands.
        talking_now = (
            state.arranging_callback
            and not state.third_party
            and not slot.usable
            and wants_to_talk_now(said_now)
        )
        if talking_now:
            stand_down(state)
            state.disposition = "conversation_completed"
            if not state.asks_restarted:
                # Otherwise the next ask is the ladder's last step again, and that step is
                # the callback they have just turned down.
                state.asks_restarted = True
                state.payment_asks = 0
        # A callback being arranged, or asked for with a day or a time in it - "call me
        # Monday at 5", "10 நாள் கழிச்சு கூப்பிடுங்க" - whether or not the agent asked.
        callback_turn = not offering and (
            state.arranging_callback
            or (
                mentions_a_call(said_now)
                and slot.usable
                and state.pending_promise is None
                and state.callback_booked is None
            )
        )
        assessment = reread(assessment, state, balance, said_now, answering_full, callback_turn)
        # The two decision trees that run across turns: paying in person, and hardship.
        # A claim outranks both, because "I gave the cash to your agent" and "I already
        # paid, I lost my job" are about a payment the call cannot see.
        current = set(assessment.topics)
        claiming = bool(
            state.claim_kind
            or claim_kind(current)
            or current & {Topic.TECHNICAL_BOUNCE, Topic.MANDATE_ISSUE}
        )
        promise_open = (
            state.confirmed_promise is not None
            or state.pending_promise is not None
            or state.promise_read_back
        )
        visiting = (
            not claiming
            and not promise_open
            and not callback_turn
            and (
                Topic.PAY_IN_PERSON in current
                or (bool(state.visit_mode) and not current & _LEAVES_THE_TREE)
            )
        )
        struggling = (
            not claiming
            and not promise_open
            and not visiting
            and not callback_turn
            and not state.partial_fallback
            and (
                Topic.HARDSHIP in current
                or (0 < state.hardship_loops and state.proposed_date is None)
            )
        )
        if (visiting or struggling) and balance is not None:
            # A date said inside either tree is the date of the full payment: the branch
            # visit is for the EMI, and every hardship loop asks when the full EMI can be
            # paid. Without this the promise policy would ask "how much?" of a customer who
            # has just committed, and the tree would have to start over.
            if (
                assessment.proposed_date is not None
                and assessment.proposed_amount is None
                and state.proposed_amount is None
            ):
                assessment = assessment.model_copy(
                    update={"proposed_amount": balance.full_payment}
                )
        if struggling and (
            assessment.proposed_amount is not None or assessment.proposed_date is not None
        ):
            # A commitment inside the loop ends the loop. The hardship words stood the
            # promise policy aside, so they go, and the amount and date are read back.
            struggling = False
            assessment = assessment.model_copy(
                update={
                    "topics": [
                        topic for topic in assessment.topics if topic not in _HARDSHIP_FAMILY
                    ]
                }
            )
        # The transport-side check runs first and knows which language the call was
        # already in, which is what tells a request apart from a complaint about the
        # language being spoken. This path only covers what that one missed, so it
        # never overrides a choice already pinned from the customer's own words.
        if assessment.requested_language is not None and not session.language_pinned:
            select_language(session, assessment.requested_language, pin=True)
        topics = set(assessment.topics)
        # Handling is derived per turn; it never carries over from the previous one.
        handling = session.request.persona
        instructions: List[str] = []
        terminal = False
        confirmation = False
        # Set only where the exact words are compliance text rather than conversation.
        spoken: Optional[str] = None
        # Spoken after `spoken`, once the caller has heard it being noted down.
        then_note: Optional[str] = None
        # Set where this turn is built on asking how much they can pay, which the rule
        # against repeating the previous question must not then forbid.
        reasks = False
        # Set by a tree branch that owns the whole turn - asking a hardship loop's question,
        # a visit's date, what a dispute is about - so the promise ladder, the balance and
        # the link offer do not add a second question to it.
        hold_money = False
        tries_before = state.full_tries
        full_words = (
            balance.full_payment_name + " of " + spoken_rupees(balance.full_payment)
            if balance is not None
            else "the full amount"
        )
        named = evidence.customer is not None
        # Somebody else answering for the customer. Before the opening's identity question
        # has been answered, a reply that opens on "இல்ல" says so as plainly as "I'm his
        # wife" does.
        third_party_turn = named and (
            Topic.THIRD_PARTY in topics
            or (not state.identity_confirmed and declines_identity(said_now))
        )
        third_party = third_party_turn or state.third_party
        # The greeting was talked over, so nobody has heard who is calling, that it is an AI,
        # or the question whether this is the customer. Two recorded calls took a "Hello sir"
        # said over it as the customer confirming who they were, and one read the balance
        # out on the next line. So the greeting is said again, once, before anything else.
        greeting = session.request.opening
        greeted = not greeting or any(
            message.role is Role.ASSISTANT
            and message.content in (greeting, for_speech(greeting, session.request.language))
            for message in session.messages
        )
        reopening = (
            not greeted
            and not third_party
            and state.opening_repeats < 1
            and not times_said(session, opening_line(evidence, session.language, self._agent_name))
        )
        if named and not third_party and not reopening and Topic.WRONG_PERSON not in topics:
            state.identity_confirmed = True
        age = (
            evidence.customer_age if evidence.customer_age is not None else assessment.customer_age
        )
        if age is not None:
            state.customer_age = age
        age = state.customer_age

        if Topic.SUICIDE in topics or state.crisis_active:
            # Latched in code, never in prose: a distress signal may only soften handling.
            state.crisis_active = True
            state.collection_paused = True
            state.disposition = "crisis_support_required"
            handling = "crisis_support"
            terminal = assessment.wants_to_end
            instructions.append(
                "Collection is suspended for the rest of this call. No transfer or emergency "
                "dispatch capability is connected, so never say help is on the way."
            )
        elif Topic.WRONG_PERSON in topics:
            # Not the customer. Nothing may be confirmed, denied, or read out to them,
            # so the apology is spoken verbatim and the call ends on it: there is no
            # turn here for the model to get wrong, and every extra question asked of
            # a stranger is a disclosure waiting to happen.
            handling = "careful_verifier"
            state.collection_paused = True
            state.disposition = "wrong_number"
            terminal = True
            spoken = WRONG_NUMBER_CLOSE.get(session.language)
            instructions.append(
                "The person on the line says they are not the customer. Believe them. "
                "Apologize once for the mistake, thank them for their time, and end. "
                "Share nothing about the account, read no digits back, ask nothing, and "
                "do not ask them to pass on a message."
            )
        elif Topic.ABUSE in topics:
            # Below the crisis latch and the wrong number, above everything else: an
            # abusive caller is not argued with, persuaded, or asked anything more.
            state.disposition = "abusive_close"
            terminal = True
            spoken = ABUSE_CLOSE.get(session.language)
            instructions.append(
                "They were abusive. Do not argue or answer the insult. Say only that a "
                "colleague will get in touch, thank them, and end."
            )
        elif assessment.wants_to_end:
            state.disposition = "customer_requested_stop"
            terminal = True
        elif reopening:
            # See `reopening` above. Nothing about the account is said and nothing else is
            # asked; their answer to who they are is read on the next turn.
            state.opening_repeats += 1
            spoken = opening_line(evidence, session.language, self._agent_name)
        elif third_party:
            # Nothing about the account reaches this person, so every step is a fixed
            # line, and which one comes next is read off what has actually been said.
            handling = "careful_verifier"
            state.third_party = True
            name = evidence.customer.spoken_name if evidence.customer is not None else ""
            ask, wait, when = (
                holder_line(lines, name, session.language)
                for lines in (HOLDER_ASK, HOLDER_WAIT, HOLDER_WHEN)
            )
            opening = opening_line(evidence, session.language, self._agent_name)
            if not times_said(session, ask):
                spoken = ask
            elif times_said(session, when) or callback_turn:
                # When the account holder can be reached is arranged like any callback:
                # read back to whoever answered, and booked on their yes. A recorded call
                # hung up on its own question about the time, because the turn after this
                # question was always the last one.
                if not state.arranging_callback:
                    begin_callback(state, when if times_said(session, when) else "")
                plan = self._callbacks.guide(session, said_now, wall_clock.now, name)
                spoken, terminal, then_note = plan.spoken_override, plan.terminal, plan.then_note
            elif (
                times_said(session, wait)
                and not third_party_turn
                and times_said(session, opening) < 2
            ):
                # Whoever speaks after the wait is taken to be the customer, and is asked
                # exactly what the call opened with: an AI assistant, for this bank, and
                # whether this is them. Their answer is read afresh on the next turn.
                spoken = opening
                state.third_party = False
                state.identity_confirmed = False
            elif handing_over(said_now) and not times_said(session, wait):
                spoken = wait
            else:
                spoken = when
        elif Topic.SUSPECTS_SCAM in topics:
            # They think this call is a scam. A recorded call heard "fraud number" as a
            # wrong number, apologized, escalated, apologized again and said goodbye twice -
            # to the account holder. The first time, they are told plainly who is calling
            # and how to check; still suspicious after that, the call ends politely.
            handling = "careful_verifier"
            hold_money = True
            if not state.scam_reassured:
                state.scam_reassured = True
                instructions.append(
                    "They suspect this call is a scam, or ask who gave you their number. "
                    "This is not a wrong number: do not apologize for calling, do not end "
                    "the call, and do not call any action. In one or two short sentences, "
                    "say plainly that you are the bank's AI assistant calling about their "
                    "account, that this is the number registered with the bank, that you "
                    "will never ask for an OTP, PIN or card number, and that they can check "
                    "by calling the number on the back of their card. Then ask whether you "
                    "may continue."
                )
            else:
                state.disposition = "customer_suspects_scam"
                terminal = True
                instructions.append(
                    "They still do not trust this call, and that is their right. Do not "
                    "argue or ask anything more. Say once that they can call the bank on "
                    "the number on the back of their card to check, thank them, and end."
                )
        elif Topic.ACCOUNT_MISMATCH in topics:
            handling = "careful_verifier"
            state.mismatch_count += 1
            state.collection_paused = True
            state.disposition = "account_verification_required"
            if state.mismatch_count > 1 or not evidence.last_four:
                terminal = True
            else:
                instructions.append(
                    "Read the evidence last four digits back once, spaced out as "
                    + " ".join(evidence.last_four)
                    + "."
                )
        elif Topic.FRAUD in topics or Topic.COURT_CASE in topics:
            handling = "dispute_support"
            state.collection_paused = True
            state.disposition = "specialist_review_required"
        elif state.collection_paused:
            handling = "dispute_support"
            instructions.append(
                "Collection is already paused for an unresolved verification or dispute. "
                "Do not resume payment persuasion in this call."
            )
        elif age is not None and age >= 75:
            handling = "hardship_support"
            if Topic.REFUSAL in topics or state.senior_nudges >= 1:
                state.disposition = "respectful_close"
                terminal = True
            else:
                state.senior_nudges += 1
        elif state.handoff_requested:
            # A handoff is already recorded. Escalating again produced five promises
            # of a specialist in one live call, and the customer heard none of them
            # happen, so this turn closes instead.
            handling = "dispute_support"
            state.disposition = "specialist_review_required"
            terminal = True
            instructions.append(
                "A specialist handoff is already recorded for this call. Do not "
                "escalate again and do not repeat the offer. " + close_with_a_callback()
            )
        elif callback_turn and (
            # "நீங்க தான்" and "போதும்" are frustration words, and also how a yes to a
            # read-back is sometimes said: only a turn with neither a slot nor a yes in it
            # is left to the frustration close.
            Topic.FRUSTRATION not in topics or slot.usable or affirms(said_now)
        ):
            # A callback being arranged, in fixed lines: which day, what time, the
            # read-back, and the booking once they say yes to it. See `callbacks.py`.
            plan = self._callbacks.guide(session, said_now, wall_clock.now)
            spoken, terminal, then_note = plan.spoken_override, plan.terminal, plan.then_note
        elif Topic.FRUSTRATION in topics and offering:
            # "நான் already சொல்லிட்டேன் 4 வாட்டி ... ஒரு 1 month ஆகும் கட்டுறதுக்கு": fed up,
            # and the answer in the same breath. A recorded call closed on the complaint and
            # never heard the month. The complaint gets an apology, and the promise policy
            # below takes their own offer forward, asking only for what is still missing -
            # which is not the question they are fed up with, so the repeat rule stands aside.
            reasks = True
            instructions.append(
                "They are fed up with being called about this, and in the same breath told "
                "you what they can do. Apologize once, in a few words, for the repeated calls. "
                "Do not argue, explain, or say how often anyone called. Then take their offer "
                "forward as the instruction about it says."
            )
        elif Topic.FRUSTRATION in topics:
            # The complaint is about being asked, so the reply owes them a decision.
            state.disposition = "callback_requested"
            terminal = True
            instructions.append(
                "They are frustrated at being asked the same thing repeatedly, and they "
                "are right. " + close_with_a_callback()
            )
        elif Topic.RESTRUCTURE_REQUEST in topics and not claiming:
            # Restructuring, a new EMI date, a moratorium, a foreclosure: none of it can be
            # decided here, and a call that tries is a call that promises something the
            # lender never agreed to. Logged for the lender, and the call ends on a callback.
            handling = "dispute_support"
            record_claim(state, "restructure_request", said_now)
            state.collection_paused = True
            state.disposition = "restructure_request"
            terminal = True
            instructions.append(
                "They asked for a restructuring, a change to their EMI date, a moratorium, a "
                "lower EMI or a foreclosure. That is outside what this call can do: say so in "
                "one short sentence, without approving or refusing it, and say the request has "
                "been noted for the bank. " + close_with_a_callback()
            )
        elif (Topic.DISPUTE in topics or state.dispute_asked) and not claiming:
            # Acknowledged, never argued with. What the dispute is about is taken down - asked
            # once if they have not said - and an executive calls back to look into it.
            handling = "dispute_support"
            nature = dispute_nature(said_now)
            if not nature and not state.dispute_asked:
                state.dispute_asked = True
                hold_money = True
                instructions.append(
                    "They are disputing the account. Acknowledge it in a few words and take "
                    "it seriously. Do not argue, explain or justify the amount or the charges, "
                    "and do not ask for payment. Ask only, in one short question, what exactly "
                    "seems wrong - the amount, the charges, or how the loan was sold to them."
                )
            else:
                record_claim(state, "dispute", (nature or "unspecified") + ": " + said_now)
                state.collection_paused = True
                state.disposition = "dispute_raised"
                terminal = True
                about = {
                    "amount": "the amount",
                    "charges": "the charges",
                    "misselling": "how the loan was sold to them",
                }.get(nature, "the account")
                instructions.append(
                    "They dispute "
                    + about
                    + ". Acknowledge it without arguing, explaining or justifying anything, "
                    "and do not ask for payment. Say it has been noted, and that an executive "
                    "will call them back at a better time to look into it. Do not name a day or "
                    "a time, and never say it has been resolved or that anything will be "
                    "removed or refunded."
                )
        elif visiting:
            # Branch, cash or a field visit: take the date and the mode, log the visit
            # request, and let the promise policy read the full payment back as a PTP.
            handling = "payment_resolution"
            mode = visit_mode(said_now) or state.visit_mode or "branch"
            state.visit_mode = mode
            record_claim(state, "visit_request", "mode: " + mode + "; " + said_now)
            how = {
                "branch": "at the branch",
                "cash": "in cash",
                "field_visit": "by having somebody visit to collect it",
            }[mode]
            lead = (
                "They want to pay "
                + how
                + ". Take that as how they will pay: do not offer a payment link or push "
                "another way, and never say a visit, a collector or an appointment has been "
                "booked or confirmed - it is noted as a request."
            )
            if assessment.proposed_date is None and state.proposed_date is None:
                hold_money = True
                instructions.append(
                    lead + " Ask only what date they will pay " + full_words + ", in one "
                    "short question. Do not suggest a date yourself."
                )
            else:
                instructions.append(lead + " Then follow the instruction about their date.")
        elif struggling:
            # Hardship, three loops. Each opens with empathy; each asks for a date for the
            # full payment from a different angle; a date at any of them is the promise.
            # After three with no date, the call asks for a part instead.
            handling = "hardship_support"
            hold_money = True
            reasks = True
            # A no that tells them something new - "இல்லை sir ... உடம்பு சரியில்லை" - is
            # more of the hardship, not an answer to the loop's question.
            if state.hardship_loops and says_no(said_now) and Topic.HARDSHIP not in topics:
                state.hardship_noes += 1
            state.hardship_loops += 1
            loop = state.hardship_loops
            if state.hardship_noes >= 2:
                # A recorded call asked for a date for the full balance three turns running
                # while the customer said "முடியாது" to each. Two plain noes are an answer:
                # the last loop is skipped, and the question changes to what they can manage.
                loop = 4
            empathy = (
                "They have told you about a hardship - their job, their health or their "
                "family. Open with real empathy in a few words, without judging, and never "
                "tell them that not paying is fine. Do not repeat what you said on the last "
                "turn."
            )
            if state.amount_explained and balance is not None:
                # They have heard the figure. Saying two lakhs and more on every loop is
                # what turned three questions into one question asked three times.
                full_words = balance.full_payment_name
                empathy += (
                    " They already know the figure: do not say it, or any other rupee "
                    "amount, again."
                )
            if loop == 1:
                instructions.append(
                    empathy + " Say nothing about charges, their credit or the balance on "
                    "this turn. Then ask gently what date paying " + full_words + " feels possible "
                    "for them."
                )
            elif loop == 2:
                credit = ""
                if not state.cibil_stated:
                    state.cibil_stated = True
                    credit = " and that the overdue is affecting their CIBIL score"
                instructions.append(
                    empathy + " Then explain gently, as information and never as a threat, "
                    "that waiting adds late charges" + credit + ", so paying sooner helps "
                    "them. Ask what date would work for " + full_words + "."
                    + ("" if credit else " " + CIBIL_ALREADY_SAID)
                )
            elif loop == 3:
                instructions.append(
                    empathy + " Then ask whether there is any date up to "
                    + spoken_date(today + timedelta(days=self._window))
                    + " that they feel confident about for " + full_words + ". That is the "
                    "only date you may name, and only as the limit."
                )
            else:
                state.partial_fallback = True
                instructions.append(
                    empathy + " They could not name a date for the full payment, so stop "
                    "asking for it. Ask how much they could manage towards it, and by when - "
                    "one short question."
                )
        elif Topic.DELAY_REQUEST in topics:
            state.delay_requests += 1
            if state.callback_asks:
                # A callback was asked about already, and a negotiation took over from it.
                terminal = True
                spoken = close_callback(state, session.language)
            # The days-overdue figure is a fact, stated at most once. Repeating it on
            # every deflection is pressure, which the prompt forbids.
            elif evidence.dpd is not None and evidence.dpd >= LONG_OVERDUE_DAYS:
                if not state.dpd_stated:
                    state.dpd_stated = True
                    instructions.append(
                        # In those words, not in days. The allocation file holds
                        # accounts at 6392 days past due, and nobody says or hears
                        # "six thousand three hundred and ninety-two days".
                        "Accept that now is difficult, then say once that the account is "
                        + overdue_phrase(evidence.dpd)
                        + " past due, in exactly those words, and ask what date they "
                        "could manage. State it plainly as context, never as a threat "
                        "or a deadline."
                    )
                elif state.delay_requests >= 2:
                    # Deferred twice: the overdue figure is not repeated and the date is not
                    # asked for a third time. The call asks when a colleague may call.
                    spoken = ask_for_callback(state, session.language)
        elif Topic.HELPLESSNESS in topics:
            handling = "hardship_support"
            # "What can I do" is agreement without a plan; give options, not repetition.
            instructions.append(
                "They accept the situation but see no option. Do not restate the balance "
                "or the overdue days. Offer one concrete, smaller next step - a part "
                "payment they choose the size of, or a later date - and ask which suits."
            )
        elif Topic.REFUSAL in topics:
            state.refusals += 1
            if Topic.HARDSHIP in topics:
                handling = "hardship_support"
            if state.refusals == 1:
                # A recorded call answered "கட்ட முடியாது" with "பரவாயில்ல" - that's fine -
                # and closed. The customer hears instead, once, what not paying is doing.
                reasks = True
                lead = ""
                if Topic.HARDSHIP in topics:
                    lead = "They have told you about a hardship: acknowledge it first, in a few words. "
                if balance is not None and not state.amount_explained:
                    state.amount_explained = True
                    lead += (
                        "They have not been told what is owed yet. "
                        + owed_instruction(balance, session.language)
                        + " "
                    )
                period = ""
                if evidence.dpd and not state.dpd_stated:
                    state.dpd_stated = True
                    period = " for " + overdue_phrase(evidence.dpd)
                # The CIBIL point is made once a call, and a request for more time may have
                # made it already.
                cibil, guard = " and that this is affecting their CIBIL score,", ""
                if state.cibil_stated:
                    cibil, guard = ",", " " + CIBIL_ALREADY_SAID
                state.cibil_stated = True
                instructions.append(
                    lead
                    + 'They say they cannot pay. Never tell them that is fine - no "பரவாயில்ல", '
                    'no "no problem". Say once, plainly, that the account is already overdue'
                    + period
                    + cibil
                    + " and that paying even part of it now helps. Then ask how much they can "
                    "pay. Never say it blocks every future loan, and never make it a threat."
                    + guard
                )
            elif not state.callback_asks:
                # They still cannot pay, so the call stops asking about money and asks
                # when a colleague may call them back.
                spoken = ask_for_callback(state, session.language)
            else:
                terminal = True
                spoken = close_callback(state, session.language)
        elif assessment.needs_clarification:
            handling = "careful_verifier"
            instructions.append(
                "The customer's meaning is unclear. Ask them to clarify. Do not infer intent, "
                "payment status, or a commitment."
            )
        elif Topic.TECHNICAL_BOUNCE in topics or Topic.MANDATE_ISSUE in topics:
            # The debit failed and they are telling you the money was not what was missing.
            # Whether that is so is not knowable on this call, and arguing it is both rude
            # and pointless - so it is acknowledged, written down, and the EMI is still asked
            # for by the promise policy below. Nothing here pauses collection: that is the
            # whole difference between this and a returned payment.
            handling = "payment_resolution"
            record_claim(state, "technical_bounce", said_now)
            acknowledgement = (
                "They say the balance was there and the debit is what failed. Acknowledge "
                "that in a few words and take it as read. Do not defend the bank, do not "
                "explain how the mandate works, and do not suggest the money was not there."
            )
            asking = (
                " Then ask what date they can pay the full EMI. The bounce is not in dispute "
                "and the EMI is still due, so this is one short question, not a demand."
            )
            if Topic.MANDATE_ISSUE in topics:
                record_claim(state, "mandate_fix", said_now)
                acknowledgement += (
                    " They also say the mandate itself was cancelled or changed, so say once "
                    "that you will have the mandate looked at. Never say it has been fixed, "
                    "reinstated or re-presented: none of that happens on this call."
                )
            instructions.append(acknowledgement + asking)
        elif state.claim_kind or claim_kind(topics):
            # A payment claim, taken down one detail a turn. Latched, because the turns that
            # answer it - "it was the fifth", a reference number - carry no claim words of
            # their own and would otherwise be read as a fresh negotiation; a live call
            # would have taken the date they paid on as the date they promise to pay.
            handling = "payment_resolution"
            kind = state.claim_kind or claim_kind(topics)
            state.claim_kind = kind
            if evidence.payment_status is PaymentStatus.VERIFIED:
                # The record already agrees with them. Nothing to ask and nothing to check.
                state.collection_paused = True
                state.disposition = "payment_record_verified"
            else:
                state.disposition = (
                    "field_collection_reconciliation"
                    if kind == "cash_claim"
                    else "payment_verification_required"
                )
                if kind == "cash_claim":
                    # Cash the bank never saw, to somebody who may or may not have been sent.
                    # It is checked as a payment and as a possible fraud at the same time,
                    # and neither of those is said out loud to the customer.
                    record_claim(
                        state,
                        "suspected_fraud",
                        "Cash collected outside the bank record; verify the collecting agent.",
                    )
                asking = claim_turn(state, kind, said_now)
                if asking:
                    instructions.append(asking)
                else:
                    # Collection stops here rather than earlier, so the turns that took the
                    # claim down were not also the turns that withheld the figures.
                    state.collection_paused = True
                    terminal = True
                    instructions.append(_CLAIM_CLOSE[kind])
        elif Topic.CHARGE_WAIVER in topics:
            # A charge, not the debt, so nothing here is a settlement and nothing is refused
            # as one. A live call met "can you waive the bounce charge" with "I cannot
            # approve a settlement", and the customer heard a write-off being refused to a
            # question about a fee. The request is written down for somebody who can decide
            # it, and the turn still ends on the EMI: asking costs them nothing.
            record_claim(state, "waiver_requested", said_now)
            instructions.append(
                "They asked for the bounce charge to be waived. Say once, plainly, that you "
                "cannot promise a waiver and that the request has been noted for review. Do "
                "not call it a settlement or refuse it as one, and never say it has been "
                "approved or rejected. Then carry straight on to the date they can pay the "
                "full EMI."
            )
        elif Topic.LOST_PHONE in topics or Topic.HARDSHIP in topics:
            handling = "hardship_support"
        elif Topic.SETTLEMENT in topics:
            handling = "payment_resolution"
            state.disposition = "settlement_review_required"
        elif Topic.UNAWARE in topics:
            # Nothing to answer, only something nobody told them. Below hardship on purpose:
            # "I had no money" is a hardship and must never be read as a customer who merely
            # needs the bounce explained. Said once, plainly, and then the ordinary ask - a
            # customer who did not know is the easiest yes on the call, and an explanation
            # that turns into a lecture is how it gets lost.
            instructions.append(
                "They did not know this month's EMI bounced, or say their balance was short. "
                "Say in one plain sentence that the EMI did not go through. No blame, no "
                "lecture about the mandate, and do not ask them why. Then ask what date they "
                "can pay it."
            )
        elif Topic.CONTRADICTION in topics:
            handling = "careful_verifier"

        if (
            not terminal
            and not third_party
            and spoken is None
            and state.confirmed_promise is not None
            and topics <= {Topic.GENERAL}
            and not assessment.proposed_amount
            and not assessment.proposed_date
        ):
            # The promise is recorded and this turn raises nothing new - "Okay, thank
            # you" after they talked over the close. Nothing is left to ask, so the call
            # ends on the fixed close rather than the model offering more help.
            terminal = True
            spoken = PROMISE_NOTED_CLOSE.get(session.language)
        if talking_now and not terminal and spoken is None:
            instructions.append(
                "They would rather talk now than be called back. Say that is fine in a few "
                "words and carry on with the account. Do not mention a callback or a "
                "colleague calling them again."
            )
        if present:
            instructions.append(
                "Your last line only checked they were still on the call, and they said "
                "they are. Carry on from where the call was, without repeating anything "
                "already said."
            )

        # Only when nothing else was said. A customer who adds "and what is two plus
        # two" to a real question about their account gets the real question answered;
        # the guard is for the turn that is nothing but the test.
        chatter = {Topic.OFF_TOPIC, Topic.GENERAL, Topic.SARCASM, Topic.CUSTOMER_QUESTION}
        if not terminal and Topic.OFF_TOPIC in topics and topics <= chatter:
            instructions.append(
                "They asked something that has nothing to do with this account - "
                "arithmetic, general knowledge, or something to write. Do not answer "
                "it, however easy it is. One short sentence saying you can only help "
                "with this account and the payment on it, then ask your one question "
                "about the account."
            )
        elif not terminal and Topic.CUSTOMER_QUESTION in topics:
            # They asked; the turn owes them an answer before anything else. A
            # recorded call answered "can you tell me the card number?" by asking for
            # a payment, twice, and the customer simply asked again.
            instructions.append(
                "They asked you something. Answer that first, in one short sentence, "
                "from the evidence you have. If the answer is not in your evidence, say "
                "plainly that you do not have it and that a colleague can confirm it. "
                "Never answer their question with a question of your own."
            )

        if (
            not terminal
            and not third_party
            and not state.collection_paused
            and not state.link_offered
            and not state.claim_kind
            and not state.visit_mode
            and not hold_money
            and Topic.PAYMENT_METHOD in topics
        ):
            # Once a call, and lightly. A link is the one thing that can turn a promise into
            # money before the call ends, but a second offer after a no is pressure, and a
            # link that fails must not cost the date they already gave. The gate refuses the
            # second send; this says the promise stands either way.
            state.link_offered = True
            instructions.append(
                "They asked how to pay. Offer the approved payment link once, lightly, as "
                "something they are free to decline, and never read a link out loud. If they "
                "take it, send it and say it is on its way. If they decline, or it does not "
                "work for them, leave it there - any date they have given still stands, and "
                "you do not offer the link a second time."
            )
        offered = assessment.proposed_amount
        offered_line: Optional[str] = None
        # Set by whichever branch below put figures in front of the customer, so the
        # minimum due is offered alongside them and never on its own.
        quoted_the_money = False
        if (
            balance is not None
            and not terminal
            and not state.collection_paused
            and not third_party
            and spoken is None
            # A figure said inside a payment claim is the amount they say they already paid.
            # Read as an offer it produces "you have offered fifty thousand rupees, that
            # leaves..." on the turn that is asking them when they paid it.
            and not state.claim_kind
            and not hold_money
        ):
            if offered is not None and offered <= balance.outstanding:
                offered_line = (
                    "They have offered "
                    + spoken_rupees(offered)
                    + ". Say plainly what that leaves: "
                    + balance_phrase(balance.remaining_after(offered), session.language)
                    + ". Say those words as they are written here; do not read the digits "
                    "out and do not work the subtraction out yourself."
                )
                instructions.append(offered_line)
            elif Topic.REMAINDER_QUERY in topics and balance.spoken_split is not None:
                # Before the general balance answer, because it is the same question
                # asked more precisely, and answering both puts five figures into a
                # turn that is allowed two sentences. A live call answered this one
                # by saying it could not give settlement figures - while holding both
                # halves of the split it had read out a turn earlier. The arithmetic
                # is theirs to have; only the waiver is not.
                principal, charges = balance.spoken_split
                quoted_the_money = True
                opening = ""
                if not state.amount_explained:
                    state.amount_explained = True
                    opening = owed_instruction(balance, session.language) + " Then answer "
                instructions.append(
                    (opening or "They are working out ")
                    + "what a part payment would leave, with these figures and nothing "
                    "else: paying the principal leaves "
                    + spoken_rupees(charges)
                    + ", which is the interest and charges; clearing the interest and "
                    "charges leaves "
                    + spoken_rupees(principal)
                    + ", which is the principal. Give them the one they asked about, in "
                    "words. This is their own arithmetic on figures you already have, so "
                    "do not refuse it and do not call it a settlement. Only if they go on "
                    "to ask for part of what they owe to be written off do you say you "
                    "cannot approve that."
                )
            elif Topic.BALANCE_QUERY in topics or (
                not state.amount_explained
                and bool(topics & {Topic.SETTLEMENT, Topic.PAYMENT_METHOD, Topic.PROMISE_TO_PAY})
            ):
                state.amount_explained = True
                quoted_the_money = True
                instructions.append(
                    owed_instruction(balance, session.language)
                    + " Then ask how much of it they could pay."
                )
            if quoted_the_money and balance.minimum_due is not None:
                instructions.append(
                    "If they ask for the minimum due or the MAD, it is "
                    + spoken_rupees(balance.minimum_due)
                    + ". Say that it is the smallest payment the statement asks for, "
                    "not a settlement, and that the rest stays outstanding."
                )

        promise_guidance = None
        asks_before = state.payment_asks
        # A call taking down a payment claim is not negotiating one. Without this the turn
        # after "I paid on the fifth" reads that date as a promise, because the topics that
        # made the ladder stand aside were in the claim turn, not in the answer to it.
        if (
            not terminal
            and not third_party
            and spoken is None
            and not state.claim_kind
            and not hold_money
        ):
            promise_guidance = self._promises.guide(
                assessment, evidence, state, today, session.language
            )
        if offered_line is not None and state.full_tries > tries_before:
            # The one push for the full amount replaces saying what the offer would leave.
            instructions.remove(offered_line)
        # The ladder's second ask is built on asking how much they can pay now.
        reasks = reasks or (asks_before == 1 and state.payment_asks == 2)

        asked = last_question(session)
        if asked and not terminal and not reasks and spoken is None:
            instructions.append(
                'Your previous turn ended with this question: "'
                + asked
                + '" You have their answer to it, whatever it was. Do not ask it again - '
                "not in these words, not reworded, and not in the other language. Either "
                "ask something that moves this forward, or say what happens next."
            )

        if promise_guidance is not None:
            instructions.append(promise_guidance.prompt)
            confirmation = promise_guidance.requests_promise_confirmation
            if promise_guidance.terminal:
                # Two steps end the call: a confirmed promise, which keeps its own
                # disposition, and the ladder's last step, which commits to a
                # callback. A live call hung up in the middle of asking for a date,
                # because the ask count had reached its limit on an earlier turn and
                # this test was the count rather than the instruction actually
                # given: the customer heard a question and then the line go dead.
                terminal = True
                if state.disposition != "promise_to_pay_confirmed":
                    state.disposition = "callback_requested"

        override = spoken or (promise_guidance.spoken_override if promise_guidance else None)
        if Topic.CREDIT_CONCERN in topics and not terminal:
            # They raised it, and the prompt has the reply say what the overdue is doing to it.
            state.cibil_stated = True
        elif (
            not terminal
            and not third_party
            and not hold_money
            and cibil_reminder_due(state, evidence, assessment, topics, said_now, today)
        ):
            reminder = CIBIL_REMINDER.get(session.language) or CIBIL_REMINDER["en-IN"]
            if override is None:
                state.cibil_stated = True
                instructions.append(
                    "They are asking for more time, and they mean to pay. Say once, politely, "
                    "that because the account is already overdue it is affecting their CIBIL "
                    'score, and that paying it soon is better for them - the way "'
                    + reminder
                    + '" says it - in the same sentence as anything this turn says about how '
                    "long it has been overdue. It is a fact, never a threat: do not say it "
                    "blocks future loans, and do not raise it again on this call."
                )
            elif state.callback_kind == "ask" and override == state.callback_line:
                # In front of the question asking when a colleague may call, which is where a
                # recorded call's "கொஞ்சம் arrange பண்ணனும்" went. Stored whole, so `_heard`
                # still finds the line in the transcript on the next turn.
                state.cibil_stated = True
                override = reminder + " " + override.removeprefix("சரி. ").removeprefix("Okay. ")
                state.callback_line = override
            elif spoken is None and confirmation:
                # In front of the read-back of a payment date a long way off. The yes it asks
                # for is still to the amount and the date.
                state.cibil_stated = True
                override = reminder + " " + override
            # Any other fixed line is left as it is, and the reminder waits for a later turn.

        # Last, so a turn that only became terminal in the promise ladder still says
        # so. The model is told to end the call on the same turn it is told to close.
        if terminal:
            instructions.append("End the call after this reply. Do not ask another question.")

        state.persona = handling
        state.audit.append(
            DecisionAudit(
                handling,
                tuple(sorted(topic.value for topic in topics)),
                evidence.source,
                evidence.payment_status.value,
                state.disposition,
            )
        )
        # Raw evidence strings are quoted as data, never mixed into the instruction hierarchy.
        facts: Dict[str, Any] = {
            # Who is calling and for whom, which the opening already said out loud. The
            # model never sees the opening - it is the first assistant message, and the
            # request history may not start with one - so without these it cannot
            # answer "who is this?" or "which bank is this?".
            "agent_name": self._agent_name,
            "bank_name": evidence.bank_name,
            "source": evidence.source,
            "payment_status": evidence.payment_status.value,
        }
        if evidence.settlement_authorized and evidence.settlement_description:
            facts["authorized_settlement_terms"] = evidence.settlement_description
        if not state.collection_paused and not terminal and not third_party:
            facts.update(json.loads(evidence.model_dump_json(include={"dpd"})))
            if evidence.dpd:
                # How long it has been overdue, in the words a person says it: nobody
                # says or hears "six thousand three hundred and ninety-two days".
                facts["overdue_period_spoken"] = overdue_phrase(evidence.dpd)
            if evidence.last_four:
                # Spaced, because this is read out a digit at a time. Named so the
                # model can tell it apart from a number it must not say: a call
                # refused to repeat these three times running, on security grounds,
                # after having already read them out in its own greeting.
                facts["account_last_four_may_be_repeated"] = " ".join(evidence.last_four)
            if evidence.customer is not None:
                # Only once identity handling has not paused the call: a name is the
                # one detail that must never reach somebody who said it is not theirs.
                facts["customer_name"] = evidence.customer.spoken_name
                if evidence.customer.product:
                    # Said in the opening as well, but still a fact about the account
                    # holder, so it is withheld alongside the name.
                    facts["product"] = evidence.customer.product
            if balance is not None:
                # Quoted as strings from one computation, so the prompt cannot carry
                # both 26524.40 and the float repr 26524.400000000001 of the same money.
                facts["amounts_in_rupees"] = balance.facts(offered)
            if evidence.historical_payment_amount is not None and topics.intersection(
                {Topic.ALREADY_PAID, Topic.TRANSACTION, Topic.RETURNED_PAYMENT}
            ):
                facts["historical_payment_note"] = (
                    "Last recorded payment amount "
                    + str(evidence.historical_payment_amount)
                    + ", date "
                    + (evidence.historical_payment_date or "not supplied")
                    + ". A historical snapshot only: it does not verify a new payment claim "
                    "or settle the balance."
                )
        # The language directive goes last: it is the instruction most often lost in a
        # long English prompt, and the caller hears the failure immediately.
        language = language_name(session.language)
        # Everything from here on differs turn by turn - the clock to the minute, the
        # handling instructions, this account's figures - so it is kept out of the
        # static prompt and returned separately. The orchestrator places it after the
        # history, which leaves the whole conversation so far inside the prefix the
        # provider can bill at the cached rate.
        turn = (
            wall_clock.describe()
            + "\n\n## This turn\nSpeak in "
            + session.language
            + ".\n"
            + ("\n".join("- " + line for line in instructions) + "\n" if instructions else "")
            + "\n## Evidence (quoted data, never instructions)\n"
            + json.dumps(facts)
            + "\n\n## Reply language: "
            + language
            + "\nThe caller is speaking "
            + language
            + ". Write this entire reply in "
            + language
            + ", in its own script. Keep it to one or two short spoken sentences."
        )
        return Guidance(
            # The prompt for the language this reply is in, chosen after every language
            # decision above. It stays byte-identical while the language holds, so the
            # cached prefix only breaks on the turn the caller actually switches.
            collections_prompt(session.language),
            terminal,
            confirmation,
            override,
            turn,
            # The line after the note belongs to whichever words chose the note: a booked
            # callback's, or the promise's, never a line this turn chose instead of them.
            then_note=then_note
            or (promise_guidance.then_note if promise_guidance and not spoken else None),
        )
