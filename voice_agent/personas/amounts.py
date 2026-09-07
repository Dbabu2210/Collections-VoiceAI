"""What the customer owes, worked out once in Python rather than by the model.

A language model asked to subtract two rupee figures mid-sentence will sometimes get
it wrong, and a wrong balance spoken to a customer is a compliance problem, not a
typo. So the split is computed here, quoted to the model as evidence, and the model's
only job is to say it in a sentence.

Interest is derived, not supplied: the workbook gives a total outstanding and a
principal, and the difference is everything else on the account - interest, late fees,
and charges together. It is described that way and never as "interest" alone, because
this data cannot separate them.
"""

from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, Optional

from voice_agent.personas.models import AccountEvidence

_PAISE = Decimal("0.01")


def _rupees(value: Decimal) -> Decimal:
    """Round to whole paise; workbook floats arrive as 26524.400000000001."""
    return value.quantize(_PAISE)


@dataclass(frozen=True)
class Balance:
    """One account's arithmetic. Every field is derived from supplied evidence only."""

    outstanding: Decimal
    principal: Optional[Decimal] = None
    charges: Optional[Decimal] = None

    def remaining_after(self, payment: Decimal) -> Decimal:
        """Return what would still be owed after a payment, never below zero."""
        return _rupees(max(self.outstanding - payment, Decimal("0")))

    def facts(self, offered: Optional[Decimal] = None) -> Dict[str, str]:
        """Return the figures as quoted strings for the evidence block.

        Strings, not floats: these are read out to a customer, and a repr like
        26524.400000000001 reaching a prompt is how a wrong number gets spoken.
        """
        values = {"total_outstanding": str(self.outstanding)}
        if self.principal is not None and self.charges is not None:
            values["principal"] = str(self.principal)
            values["interest_fees_and_charges"] = str(self.charges)
        if offered is not None:
            values["customer_offered"] = str(_rupees(offered))
            values["remaining_after_that_payment"] = str(self.remaining_after(offered))
        return values


def breakdown(evidence: AccountEvidence) -> Optional[Balance]:
    """Split the outstanding total into principal and everything else.

    Returns None when there is no outstanding figure to talk about. The principal
    split is dropped rather than guessed when it is missing or larger than the total,
    since a negative charge figure would be worse than no figure at all.
    """
    if evidence.outstanding_amount is None or evidence.outstanding_amount <= 0:
        return None
    total = _rupees(evidence.outstanding_amount)
    principal = evidence.principal_amount
    if principal is None or principal <= 0 or principal > total:
        return Balance(total)
    return Balance(total, _rupees(principal), _rupees(total - principal))
