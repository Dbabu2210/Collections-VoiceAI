"""
send_payment_link(account_id)

create_promise_to_pay(
    account_id,
    amount,
    date
)

schedule_callback(
    account_id,
    datetime
)

escalate_to_human(
    account_id,
    reason
)

mark_dispute(
    account_id
)

check_payment(account_id)
"""
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime

logger = logging.getLogger("agent_tools")


@dataclass
class ToolResult:
    ok: bool
    detail: str


def send_payment_link(account_id: str) -> str:
    link = f"https://pay.example-bank.com/{account_id}/{uuid.uuid4().hex[:10]}"
    logger.info("payment link for %s: %s", account_id, link)
    return link


def create_promise_to_pay(account_id: str, amount: float, date: str) -> ToolResult:
    logger.info("PTP created for %s: amount=%s date=%s", account_id, amount, date)
    return ToolResult(ok=True, detail=f"ptp recorded for {date}")


def schedule_callback(account_id: str, when: datetime) -> ToolResult:
    logger.info("callback scheduled for %s at %s", account_id, when.isoformat())
    return ToolResult(ok=True, detail=f"callback scheduled for {when.isoformat()}")


def escalate_to_human(account_id: str, reason: str) -> ToolResult:
    logger.info("escalating %s to human: %s", account_id, reason)
    return ToolResult(ok=True, detail=f"escalated: {reason}")


def mark_dispute(account_id: str) -> ToolResult:
    logger.info("account %s marked disputed", account_id)
    return ToolResult(ok=True, detail="disputed")


def check_payment(account_id: str) -> bool:
    """Stub: no payment gateway wired up yet. Wire this to the bank's payment
    webhook/API; the instant it returns True, every in-flight action for this
    account must stop (hard invariant)."""
    logger.info("check_payment stub called for %s", account_id)
    return False
