"""Typed persona decisions and evidence, separate from provider payloads."""

import json
from dataclasses import dataclass, field
from datetime import date, datetime, time
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Topic(str, Enum):
    """Supported call situations; these are signals, not verified facts."""

    GENERAL = "general"
    ACCOUNT_MISMATCH = "account_mismatch"
    ALREADY_PAID = "already_paid"
    LOST_PHONE = "lost_phone"
    RETURNED_PAYMENT = "returned_payment"
    GOVERNMENT_COMPLAINT = "government_complaint"
    TRANSACTION = "transaction"
    FRAUD = "fraud"
    SUICIDE = "suicide"
    SETTLEMENT = "settlement"
    COURT_CASE = "court_case"
    ABUSE = "abuse"
    SARCASM = "sarcasm"
    HARDSHIP = "hardship"
    REFUSAL = "refusal"
    CREDIT_CONCERN = "credit_concern"
    PAYMENT_METHOD = "payment_method"
    CONTRADICTION = "contradiction"
    PROMISE_TO_PAY = "promise_to_pay"
    # "Not now", "call me later": intent to delay without refusing outright.
    DELAY_REQUEST = "delay_request"
    # "Yeah I know, what can I do": the customer accepts the debt but sees no option.
    HELPLESSNESS = "helplessness"
    # "You keep asking me the same thing", "you called me". Being asked again is the
    # cause, so the reply must commit to something rather than ask a further question.
    FRUSTRATION = "frustration"
    # "How much do I owe?": answered with the arithmetic, not another question.
    BALANCE_QUERY = "balance_query"
    # "If I clear the interest, how much is left?" - the customer doing arithmetic on
    # the split they were just given. Distinct from SETTLEMENT, which is asking for
    # part of the debt to be written off: this one is answered with the figures,
    # because refusing it reads as the agent not knowing its own account.
    REMAINDER_QUERY = "remainder_query"
    # "Wrong number", "no one by that name here": the person on the line is not the
    # customer. Distinct from ACCOUNT_MISMATCH, which is the customer disputing the
    # digits of their own account, and handled the opposite way - nothing is read
    # back to a stranger, the call apologizes and ends.
    WRONG_PERSON = "wrong_person"
    # "Shankar Dayal-oda பொண்டாட்டிகிட்ட பேசுறீங்க", "he's not home": the right number,
    # but somebody else answering for the customer. Not a wrong number, so the call
    # asks for the account holder instead of apologizing - and tells this person nothing.
    THIRD_PARTY = "third_party"
    # Arithmetic, general knowledge, a joke, the weather. Nothing to do with this
    # account, and answering it turns a collections call into a chat assistant.
    OFF_TOPIC = "off_topic"
    # They asked something of their own. Not a topic so much as a direction: this turn
    # owes them an answer, and it is not a turn on which to push for a payment.
    CUSTOMER_QUESTION = "customer_question"


class Assessment(BaseModel):
    """Untrusted model interpretation, validated before deterministic policy runs."""

    model_config = ConfigDict(extra="forbid")
    topics: List[Topic] = Field(default_factory=list, max_length=20)
    requested_language: Optional[str] = None
    customer_age: Optional[int] = Field(default=None, ge=0, le=120)
    wants_to_end: bool = False
    proposed_amount: Optional[Decimal] = Field(default=None, gt=0)
    proposed_date: Optional[date] = None
    confirms_proposal: bool = False
    declines_proposal: bool = False
    # Set with declines_proposal when the objection is to the amount, not only the date.
    declines_amount: bool = False
    needs_clarification: bool = False
    # A date said as a span - "1 week", "10 நாள்" - so the read-back can name the span
    # next to the date it resolves to, instead of a date the customer never said.
    date_span_count: Optional[int] = Field(default=None, ge=1, le=365)
    date_span_unit: Optional[Literal["day", "week", "month"]] = None
    # "Okay" or "So" on its own: not an answer to anything, so it spends no ask.
    filler_only: bool = False


class CustomerProfile(BaseModel):
    """Who this call is for: the name spoken aloud and the account they recognize.

    TRAI requires the customer to hear who is calling, on whose behalf, and about
    which account before anything else is discussed, so the opening cannot be built
    from a masked row alone - it needs a name and a reference the customer will
    recognize as theirs.

    Only what is actually said out loud is kept. The name, an optional honorific, a
    masked tail, and the product are enough to greet somebody correctly; addresses,
    phone numbers, employers and full account numbers stay in the source file.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(min_length=1, max_length=120)
    # Never inferred from the name. Guessing a customer's gender from "RAGHU G S" and
    # addressing them by that guess is worse than using no honorific at all, so this
    # is supplied by the record or left out, and the greeting adapts either way.
    salutation: Optional[str] = Field(default=None, pattern=r"^(?:Mr|Ms|Mrs|Dr)$")
    # The digits the customer recognizes, already masked by the adapter: a card tail
    # for a card, an account tail for a loan. Never a full number.
    account_tail: Optional[str] = Field(default=None, pattern=r"^\d{4}$")
    # "credit card", "personal loan": what the customer calls the thing being
    # discussed, so the opening names it rather than saying "your account".
    product: Optional[str] = Field(default=None, max_length=60)

    @field_validator("name", "product", mode="before")
    @classmethod
    def _readable(cls, value: object) -> object:
        """Collapse the source file's spacing and shouting into a speakable name.

        Allocation dumps carry "SHANKAR DAYAL  DEEPAK". Read aloud that is still the
        right name, but it is title case that survives a text-to-speech voice and an
        operator's screen equally well.
        """
        if not isinstance(value, str):
            return value
        collapsed = " ".join(value.split())
        return collapsed.title() if collapsed.isupper() else collapsed

    @property
    def spoken_name(self) -> str:
        """Return the single name to greet them with.

        The first name only: "Hi Shankar" is a greeting, "Hi Shankar Dayal Deepak" is
        a database row. The full name is kept for the identity question, where saying
        all of it is the point.
        """
        return self.name.split()[0]

    @property
    def formal_name(self) -> str:
        """Return the honorific and full name, or the full name when none is known."""
        return (self.salutation + ". " + self.name) if self.salutation else self.name


class PaymentStatus(str, Enum):
    """Evidence states; no record found does not prove nonpayment."""

    VERIFIED = "verified"
    NOT_FOUND = "not_found"
    UNKNOWN = "unknown"
    RETURNED = "returned"


class AccountEvidence(BaseModel):
    """Trusted adapter output. Demo records must explicitly identify their source."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    account_id: str
    bank_name: str = "Demo Bank"
    last_four: Optional[str] = Field(default=None, pattern=r"^\d{4}$")
    # Present when the source record names the customer. Absent records still work:
    # the greeting falls back to one that identifies the bank without a name.
    customer: Optional[CustomerProfile] = None
    customer_age: Optional[int] = Field(default=None, ge=0, le=120)
    payment_status: PaymentStatus = PaymentStatus.UNKNOWN
    payment_reference: Optional[str] = None
    payment_date: Optional[str] = None
    source: str = "unavailable"
    checked_at: Optional[str] = None
    settlement_authorized: bool = False
    settlement_description: Optional[str] = None
    dpd: Optional[int] = Field(default=None, ge=0)
    outstanding_amount: Optional[Decimal] = Field(default=None, ge=0)
    principal_amount: Optional[Decimal] = Field(default=None, ge=0)
    historical_payment_amount: Optional[Decimal] = Field(default=None, ge=0)
    historical_payment_date: Optional[str] = None
    # The figures a customer who knows the trade asks for by name: MAD on a card
    # statement, the total overdue, the instalment on a loan. Supplied or unknown,
    # never derived - an invented minimum due is a wrong figure spoken to a customer.
    minimum_due: Optional[Decimal] = Field(default=None, ge=0)
    total_overdue: Optional[Decimal] = Field(default=None, ge=0)
    emi_amount: Optional[Decimal] = Field(default=None, ge=0)


@dataclass(frozen=True)
class PaymentPromise:
    """An explicit customer commitment; neither a payment nor a settlement approval."""

    amount: Decimal
    due_date: date
    confirmed_at: Optional[datetime] = None


@dataclass(frozen=True)
class ToolCall:
    """One model-requested action, before any policy decision has been applied."""

    id: str
    name: str
    arguments: str

    def parsed(self) -> Dict[str, Any]:
        """Return decoded arguments, or an empty mapping for unusable JSON."""
        try:
            decoded = json.loads(self.arguments or "{}")
        except ValueError:
            return {}
        return decoded if isinstance(decoded, dict) else {}


@dataclass(frozen=True)
class ToolAudit:
    """One model-requested action and what the Python gate decided about it.

    `allowed` records the gate's decision, not the model's intent: a denied call
    never reached `agent_tools`, and `detail` then carries the refusal the model saw.
    A callback the call policy booked itself, after a read-back, is recorded here too,
    and its `detail` says so.
    """

    tool: str
    allowed: bool
    detail: str


@dataclass(frozen=True)
class DecisionAudit:
    """Record the selected handling policy and evidence source for each caller turn."""

    persona: str
    topics: Tuple[str, ...]
    evidence_source: str
    payment_status: str
    disposition: str


@dataclass
class ConversationState:
    """Per-call policy memory; never stored on a shared persona service."""

    persona: str = "empathetic_collector"
    mismatch_count: int = 0
    crisis_active: bool = False
    collection_paused: bool = False
    senior_nudges: int = 0
    # The days-overdue fact is stated at most once; repeating it is pressure.
    dpd_stated: bool = False
    delay_requests: int = 0
    # The balance split is also a once-per-call fact, for the same reason.
    amount_explained: bool = False
    # How many times this call has asked the customer to name a callback time. Asking
    # a third time is what turned a deferral into a complaint.
    callback_asks: int = 0
    # How many times this call has asked what they can pay. A recorded call asked it
    # four times in the same words - "இப்போதைக்கு எவ்வளவு கட்ட முடியும்?" - because
    # nothing counted the asking. Each step of this changes what the next turn does.
    payment_asks: int = 0
    # Cleared once, the first time a full amount and date are read back, and never again.
    asks_reset: bool = False
    # Set the first time a read-back gets an answer that is neither yes nor no; that
    # first answer spends no ask, and later ones do, so the call stays bounded.
    readback_reminded: bool = False
    # Set by ActionGate once a handoff is recorded, so the model cannot promise a
    # specialist repeatedly and no turn claims a transfer that never happens.
    handoff_requested: bool = False
    customer_age: Optional[int] = None
    disposition: str = "conversation_completed"
    audit: List[DecisionAudit] = field(default_factory=list)
    tool_audit: List[ToolAudit] = field(default_factory=list)
    pending_promise: Optional[PaymentPromise] = None
    promise_read_back: bool = False
    proposed_amount: Optional[Decimal] = None
    proposed_date: Optional[date] = None
    # The span the proposed date was said as, e.g. (10, "day"); None for a named date.
    proposed_span: Optional[Tuple[int, str]] = None
    confirmed_promise: Optional[PaymentPromise] = None
    # Set when the agent has just asked whether the caller is still on the line, so a
    # bare "ஆமா" is read as an answer to that and never as a yes to a pending read-back.
    presence_check: bool = False
    # Set once the person on the line has answered the opening's identity question
    # without denying it. Until then a bare "இல்ல" means they are not the customer.
    identity_confirmed: bool = False
    # Set while somebody else is answering for the customer: nothing about the account
    # reaches them, and the call asks for the account holder instead.
    third_party: bool = False
    # How many times they have said they cannot pay. Only the first hears the CIBIL point.
    refusals: int = 0
    # Set once the CIBIL score has come up - on a refusal, a part offer, their own question
    # about it, or a customer who means to pay asking for more time. Whichever is first is
    # the only one: the same fact said twice in a call starts to sound like pressure.
    cibil_stated: bool = False
    # Set once a part offer has had its one push for the full amount.
    full_amount_pushed: bool = False
    # Set on the turn the full amount is asked for and cleared on the next, so only the
    # reply to that question can be read as keeping to the earlier offer.
    awaiting_full_answer: bool = False
    # Set while the call is arranging a callback - the day, the time, the read-back -
    # and cleared once it is booked, given up on, or an offer of money takes over.
    arranging_callback: bool = False
    # The slot gathered so far, from what the customer said or what they agreed to.
    callback_day: Optional[date] = None
    callback_time: Optional[time] = None
    # The instant last read back to them, and the fixed line the flow last chose. The
    # line is compared with the transcript, so a read-back that was talked over is
    # never booked on the strength of a later "சரி".
    callback_offer: Optional[datetime] = None
    callback_line: str = ""
    callback_kind: str = ""
    # Answers in the flow with nothing usable in them; the second one ends it.
    callback_unusable: int = 0
    callback_booked: Optional[datetime] = None
    # Set once a caller who wants to talk now, not be called back, has restarted the ask
    # ladder: once a call, so a caller who keeps saying it still reaches an end.
    asks_restarted: bool = False
    # How many times the greeting has been said again because nobody heard it the first time.
    opening_repeats: int = 0
    # What the last reply spent - asks, once-per-call facts, the repeated greeting - as it
    # stood before that reply, put back when the reply never reached the transcript.
    unheard_restore: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Guidance:
    """Policy instructions for the reply; terminal means end after speaking it.

    The two prompt halves are split by how often they change, because the provider
    bills a reused prefix at a lower rate. `prompt` is the static prompt for the reply
    language - identical on every turn answered in that language, and replaced only
    when the call changes language - and belongs at the front of the request; `turn`
    holds the clock, the handling instructions, and the evidence, which differ each time.
    """

    prompt: str
    terminal: bool = False
    requests_promise_confirmation: bool = False
    spoken_override: Optional[str] = None
    turn: str = ""
    # Spoken after `spoken_override`, once the caller has heard a moment of the note
    # being typed: "I'll note that down", then the typing, then this.
    then_note: Optional[str] = None

    @property
    def full_prompt(self) -> str:
        """Return both halves in reading order, for inspection and assertions.

        A request must still send them as separate messages with the history in
        between. Joining them here and sending that is exactly the shape that makes
        every turn a cache miss, so nothing on the call path uses this.
        """
        return self.prompt + self.turn
