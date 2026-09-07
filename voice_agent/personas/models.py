"""Typed persona decisions and evidence, separate from provider payloads."""

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field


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
    needs_clarification: bool = False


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
    confirmed_promise: Optional[PaymentPromise] = None


@dataclass(frozen=True)
class Guidance:
    """Policy instructions for the reply; terminal means end after speaking it."""

    prompt: str
    terminal: bool = False
    requests_promise_confirmation: bool = False
    spoken_override: Optional[str] = None
