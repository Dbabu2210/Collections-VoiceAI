"""Gated tool execution: the model may ask, Python decides, `agent_tools` acts.

The model is given real function schemas and may request any of them. Every request
passes `ActionGate.execute`, which resolves the call against this call's policy state
before anything runs. A denial is not an error: the refusal text goes back to the model
as the tool result, so the reply is written knowing the action did not happen.

Two rules are structural rather than advisory:

- `create_promise_to_pay` is never executable. `promises.py` owns commitments through an
  explicit two-step read-back, and a model that could record one directly would bypass
  the confirmation the customer actually heard.
- While a crisis is latched or collection is paused, only a handoff is permitted. Those
  gates exist precisely so that collection actions stop, and a tool call must not be a
  way around them.
- A handoff happens once per call. Repeating it is not a second handoff, it is a second
  promise to the customer that nothing visible follows, and the policy closes the call
  on the next turn instead.
"""

import json
from typing import Any, Dict, Mapping, Sequence, Tuple

from agent_tools import tool
from voice_agent.personas.models import ToolAudit, ToolCall
from voice_agent.personas.scheduling import parse_callback
from voice_agent.shared.models import CallSession
from voice_agent.shared.usage import current_usage

# Bounds one turn's tool activity. Each round is an extra model round trip the caller
# waits through in silence, so the budget is small on purpose.
MAX_TOOL_ROUNDS = 2
MAX_TOOL_CALLS_PER_ROUND = 2


# Sent to the provider as the `tools` parameter. Account identity is deliberately not a
# parameter: the gate supplies the session's own account so the model cannot name another.
TOOL_SCHEMAS: Tuple[Dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "send_payment_link",
            "description": (
                "Send this customer a payment link by SMS when they ask how to pay or "
                "ask for a link. Returns the link that was sent."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_payment",
            "description": (
                "Check whether a payment has been received on this account since the "
                "supplied evidence snapshot was taken. Read-only."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_callback",
            "description": (
                "Record that the customer asked to be called back at a stated day and "
                "time. Use only once they have named both; never to end an awkward turn. "
                "Working days only, Monday to Friday, inside calling hours."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "when": {
                        "type": "string",
                        "description": (
                            "ISO 8601 date-time in India Standard Time, including the "
                            "time of day, for example 2026-09-08T15:30. A date on its "
                            "own is rejected: ask what time first."
                        ),
                    }
                },
                "required": ["when"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": (
                "Hand this call to a human specialist for a dispute, a settlement "
                "request, a distressed customer, or anything you cannot resolve."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "Short handoff reason."}
                },
                "required": ["reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mark_dispute",
            "description": "Flag the account as disputed when the customer disputes the debt.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_promise_to_pay",
            "description": (
                "Record a confirmed promise to pay. You cannot call this: commitments "
                "are recorded by the call policy after the customer confirms a read-back."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "date": {"type": "string", "description": "ISO 8601 date."},
                },
                "required": ["amount", "date"],
            },
        },
    },
)

# Permitted while a crisis is latched or collection is paused. Everything else is a
# collection action, and those gates exist to stop collection actions.
_PAUSE_SAFE = frozenset({"escalate_to_human", "mark_dispute", "check_payment"})


class ActionGate:
    """Resolve one call's tool requests against that call's policy state.

    Bound to exactly one `CallSession`; never share an instance between calls. Every
    resolution appends a `ToolAudit`, so the transcript of attempted actions survives
    into the outcome whether or not the action ran.
    """

    def __init__(self, session: CallSession) -> None:
        """Accept the session whose policy state and account this gate speaks for."""
        self._session = session
        self._rounds = 0

    @property
    def schemas(self) -> Sequence[Mapping[str, Any]]:
        """Return the schemas offered to the model for this call."""
        return TOOL_SCHEMAS

    def _refuse(self, name: str, reason: str) -> str:
        self._session.conversation.tool_audit.append(ToolAudit(name, False, reason))
        self._count(name, False)
        return json.dumps({"ok": False, "error": reason})

    def _allow(self, name: str, payload: Dict[str, Any]) -> str:
        detail = json.dumps(payload)
        self._session.conversation.tool_audit.append(ToolAudit(name, True, detail))
        self._count(name, True)
        return json.dumps({"ok": True, **payload})

    @staticmethod
    def _count(name: str, allowed: bool) -> None:
        """Note the decision on the usage ledger; a refusal costs a round trip too."""
        usage = current_usage()
        if usage is not None:
            usage.tool(name, allowed)

    def begin_round(self) -> bool:
        """Consume one tool round; return False once this turn's budget is spent."""
        if self._rounds >= MAX_TOOL_ROUNDS:
            return False
        self._rounds += 1
        return True

    async def execute(self, call: ToolCall) -> str:
        """Resolve one requested action; return the JSON result string the model reads.

        Never raises for a refused or malformed call: the model must be able to keep
        speaking, and a refusal it can read produces a better reply than a failed turn.
        """
        name = call.name
        state = self._session.conversation
        account = self._session.request.account_id
        if name == "create_promise_to_pay":
            return self._refuse(
                name,
                "Refused. You cannot record a commitment. Read the amount and date back "
                "to the customer and let the call policy record it once they confirm.",
            )
        if state.crisis_active and name not in {"escalate_to_human"}:
            return self._refuse(name, "Refused. Collection is suspended for this call.")
        if state.collection_paused and name not in _PAUSE_SAFE:
            return self._refuse(
                name, "Refused. Collection is paused pending verification or a dispute."
            )
        # Somebody answering for the customer may still say when to call them back.
        if state.third_party and name not in _PAUSE_SAFE | {"schedule_callback"}:
            return self._refuse(name, "Refused. The person on the line is not the customer.")
        if name == "send_payment_link":
            # Once only. A link the customer declined, or one that did not work for them, is
            # not an invitation to send another: the call policy offers it a single time and
            # keeps whatever date they gave, so a second send is the model pushing.
            # A customer paying at the branch, in cash or through a visit has said how they
            # will pay, and a link on top of that is a second way being pushed at them.
            if state.visit_mode:
                return self._refuse(
                    name,
                    "Refused. The customer will pay in person, which is noted. Do not send or "
                    "offer a payment link; their date still stands.",
                )
            if state.link_sent:
                return self._refuse(
                    name,
                    "Refused. A payment link has already been sent on this call. Do not send "
                    "another and do not offer one again. Any date they have given still "
                    "stands; say what happens next instead.",
                )
            state.link_sent = True
            return self._allow(name, {"payment_link": tool.send_payment_link(account)})
        if name == "check_payment":
            # False means "no new payment seen", never "the customer did not pay".
            received = tool.check_payment(account)
            return self._allow(
                name,
                {
                    "payment_received_since_snapshot": received,
                    "note": "A stub check with no gateway connected. Absence is not proof "
                    "of nonpayment; do not tell the customer their payment is missing.",
                },
            )
        if name == "schedule_callback":
            # Once only. The call policy books a callback itself after reading it back,
            # and a second booking is a second colleague calling at another time.
            if state.callback_booked is not None:
                return self._refuse(
                    name,
                    "Refused. A callback is already booked for "
                    + state.callback_booked.isoformat()
                    + ". Do not book another and do not name a different day.",
                )
            # The calling window is enforced here, not in the prompt: a model that
            # misreads a weekday must not be able to book a Saturday call.
            when, reason = parse_callback(call.parsed().get("when"))
            if when is None:
                return self._refuse(name, reason)
            return self._allow(name, {"detail": tool.schedule_callback(account, when).detail})
        if name == "escalate_to_human":
            # Once only. A live call escalated five times and promised a specialist on
            # every one of them, none of which the customer could see happen.
            if state.handoff_requested:
                return self._refuse(
                    name,
                    "Refused. A handoff is already recorded for this call. Say once that a "
                    "colleague will call them back, and close. Do not promise it again and "
                    "do not say you are transferring the call now.",
                )
            reason = str(call.parsed().get("reason", "")).strip()[:200] or "unspecified"
            state.handoff_requested = True
            state.disposition = "specialist_review_required"
            return self._allow(name, {"detail": tool.escalate_to_human(account, reason).detail})
        if name == "mark_dispute":
            state.collection_paused = True
            state.disposition = "specialist_review_required"
            return self._allow(name, {"detail": tool.mark_dispute(account).detail})
        return self._refuse(name, "Refused. Unknown action.")
