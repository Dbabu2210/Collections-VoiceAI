"""What the customer owes, worked out once in Python rather than by the model.

A language model asked to subtract two rupee figures mid-sentence will sometimes get
it wrong, and a wrong balance spoken to a customer is a compliance problem, not a
typo. So the split is computed here, quoted to the model as evidence, and the model's
only job is to say it in a sentence.

Interest is derived, not supplied: the workbook gives a total outstanding and a
principal, and the difference is everything else on the account - interest, late fees,
and charges together. It is described that way and never as "interest" alone, because
this data cannot separate them.

Every figure is spoken without its paise, which means the figures a customer hears
cannot each be truncated on their own: 26524.40 outstanding on 21436.88 principal is
said as "twenty-six thousand, five hundred and twenty-four", "twenty-one thousand,
four hundred and thirty-six" and "five thousand, eighty-seven", and a customer adding
the last two together is a rupee short of the first. So the spoken split is
reconciled here, in `spoken_split`, and the exact figures are still quoted alongside
it as evidence.
"""

from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, Optional, Tuple

from voice_agent.personas.models import AccountEvidence
from voice_agent.shared.numbers import balance_phrase, spoken_rupees

_PAISE = Decimal("0.01")


def _rupees(value: Decimal) -> Decimal:
    """Round to whole paise; workbook floats arrive as 26524.400000000001."""
    return value.quantize(_PAISE)


def _whole(value: Decimal) -> Decimal:
    """Return the whole rupees in a figure, the way every spoken figure drops paise."""
    return Decimal(int(value))


def _optional(value: Optional[Decimal]) -> Optional[Decimal]:
    """Round a supplied figure, and treat a zero or missing one as no figure at all."""
    return _rupees(value) if value is not None and value > 0 else None


@dataclass(frozen=True)
class Balance:
    """One account's arithmetic. Every field is derived from supplied evidence only.

    The last three are not arithmetic at all: they are the figures a customer asks for
    by name - MAD, total overdue, the EMI - carried here so the turn can quote them
    from the same place as the balance, or say plainly that this account has none.
    """

    outstanding: Decimal
    principal: Optional[Decimal] = None
    charges: Optional[Decimal] = None
    minimum_due: Optional[Decimal] = None
    total_overdue: Optional[Decimal] = None
    emi: Optional[Decimal] = None

    def remaining_after(self, payment: Decimal) -> Decimal:
        """Return what would still be owed after a payment, never below zero."""
        return _rupees(max(self.outstanding - payment, Decimal("0")))

    @property
    def spoken_split(self) -> Optional[Tuple[Decimal, Decimal]]:
        """Return the principal and the charges as the whole rupees to say out loud.

        Both are truncated for speech, so only two of the three figures can be
        truncated independently without the customer's own addition failing. The
        total and the principal are the supplied figures and each keeps its whole
        rupees; the charges stay the residual here exactly as they are in
        `breakdown`, so the two figures the customer hears always add up to the
        total they were told they owe.
        """
        if self.principal is None or self.charges is None:
            return None
        principal = _whole(self.principal)
        return principal, _whole(self.outstanding) - principal

    def facts(self, offered: Optional[Decimal] = None) -> Dict[str, str]:
        """Return the figures as quoted strings for the evidence block.

        Strings, not floats: these are read out to a customer, and a repr like
        26524.400000000001 reaching a prompt is how a wrong number gets spoken.

        Each figure is given twice: the exact value, and the words for saying it out
        loud. A model handed "227877.03" says "two two seven eight seven seven point
        zero three" often enough that the words have to be supplied rather than asked
        for, and the spoken form is the one the customer hears.
        """
        values = {
            "total_outstanding": str(self.outstanding),
            "total_outstanding_spoken": spoken_rupees(self.outstanding),
        }
        split = self.spoken_split
        if self.principal is not None and self.charges is not None and split is not None:
            principal, charges = split
            values["principal"] = str(self.principal)
            values["principal_spoken"] = spoken_rupees(principal)
            values["interest_fees_and_charges"] = str(self.charges)
            values["interest_fees_and_charges_spoken"] = spoken_rupees(charges)
            # The two part payments a customer asks about by name - "if I clear the
            # interest, what is left?" - answered from the same split rather than
            # left for the model to subtract, or refused as a settlement question.
            values["paying_the_principal_would_leave_spoken"] = spoken_rupees(charges)
            values["paying_the_interest_and_charges_would_leave_spoken"] = spoken_rupees(principal)
        for label, amount in (
            ("minimum_due", self.minimum_due),
            ("total_overdue", self.total_overdue),
            ("monthly_emi", self.emi),
        ):
            if amount is not None:
                values[label] = str(amount)
                values[label + "_spoken"] = spoken_rupees(amount)
        if offered is not None:
            values["customer_offered"] = str(_rupees(offered))
            values["customer_offered_spoken"] = spoken_rupees(offered)
            values["remaining_after_that_payment"] = str(self.remaining_after(offered))
            values["remaining_after_that_payment_spoken"] = spoken_rupees(
                self.remaining_after(offered)
            )
        return values


def owed_instruction(balance: Balance, language: str) -> str:
    """Return the instruction for telling the customer what is owed, once.

    One wording, used by every turn that states the balance - the answer to "how much
    do I owe", and the first ask for a payment - because two wordings drift apart and
    the customer hears the difference as two different figures.

    The split is dictated as two figures in one sentence rather than as a phrase to
    translate. Told that the remainder was "interest, fees and charges together", a
    live call said "five thousand, eighty-seven rupees interest, அப்புறம் charges" -
    it read the three nouns as a list and put the figure on the first one, leaving a
    charges line with no number against it and a customer who now believes there is a
    fourth figure nobody has told them.
    """
    split = balance.spoken_split
    if split is None:
        return (
            'State the total outstanding once, in these exact words: "'
            + balance_phrase(balance.outstanding, language)
            + '". The principal split is not in the evidence, so do not state or '
            "estimate one."
        )
    principal, charges = split
    return (
        "Give them the money clearly, once, starting with these exact words: "
        + balance_phrase(balance.outstanding, language)
        + ". Then say, in one more sentence, that "
        + spoken_rupees(principal)
        + " of that is principal and the remaining "
        + spoken_rupees(charges)
        + " is interest and charges. Say the words, never the digits. Both figures "
        "carry their own amount: never name one of them without its figure, never "
        "add a third, and never change one."
    )


def breakdown(evidence: AccountEvidence) -> Optional[Balance]:
    """Split the outstanding total into principal and everything else.

    Returns None when there is no outstanding figure to talk about. The principal
    split is dropped rather than guessed when it is missing or larger than the total,
    since a negative charge figure would be worse than no figure at all.
    """
    if evidence.outstanding_amount is None or evidence.outstanding_amount <= 0:
        return None
    total = _rupees(evidence.outstanding_amount)
    named = {
        "minimum_due": _optional(evidence.minimum_due),
        "total_overdue": _optional(evidence.total_overdue),
        "emi": _optional(evidence.emi_amount),
    }
    principal = evidence.principal_amount
    if principal is None or principal <= 0 or principal > total:
        return Balance(total, **named)
    return Balance(total, _rupees(principal), _rupees(total - principal), **named)
