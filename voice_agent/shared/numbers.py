"""Money and dates as a person says them on the phone.

The deterministic sentences - the promise read-back and its confirmation - bypass the
model, so whatever is written here is exactly what the customer hears. A live call
produced "That would leave 103558.00 rupees outstanding. Can you confirm that you will
pay 50000 rupees by 2026-09-21?", which is a database row read aloud, and the customer
answered "புரியல" - I do not understand.

English number words serve both languages on purpose. Tamil speakers say amounts and
dates in English constantly - "fifty thousand ரூபாய்", "September twenty-first" - so
this is the code-mix a Tamil call actually uses, not a shortcut around Tamil numerals.
Writing Tamil numeral morphology (ஒரு லட்சத்து மூவாயிரத்து...) unverified by a Tamil
speaker would risk saying a wrong figure to a customer, which is the one thing that
must not happen.
"""

from datetime import date
from decimal import Decimal
from typing import List

_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
# Only the words whose ordinal is not simply "+th". Everything else is regular.
_ORDINALS = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}


def _under_hundred(value: int) -> str:
    if value < 20:
        return _ONES[value]
    tens, ones = divmod(value, 10)
    return _TENS[tens] + ("-" + _ONES[ones] if ones else "")


def _under_thousand(value: int) -> str:
    hundreds, rest = divmod(value, 100)
    if not hundreds:
        return _under_hundred(rest)
    words = _ONES[hundreds] + " hundred"
    return words + (" and " + _under_hundred(rest) if rest else "")


def in_words(value: int) -> str:
    """Return an integer in Indian-system English words: crore, lakh, thousand.

    "One lakh three thousand five hundred and fifty-eight", not "one hundred and three
    thousand": the customer is in India and the grouping they expect is the local one.
    """
    if value < 0:
        raise ValueError("Spoken amounts are never negative")
    if value < 1000:
        return _under_thousand(value)
    parts: List[str] = []
    crore, value = divmod(value, 10_000_000)
    lakh, value = divmod(value, 100_000)
    thousand, rest = divmod(value, 1000)
    if crore:
        parts.append(in_words(crore) + " crore")
    if lakh:
        parts.append(_under_thousand(lakh) + " lakh")
    if thousand:
        parts.append(_under_thousand(thousand) + " thousand")
    if rest:
        parts.append(_under_thousand(rest))
    return " ".join(parts)


def rupees(amount: Decimal) -> str:
    """Return a rupee figure as spoken words, without the paise.

    Paise are dropped, not rounded up: nobody says "twenty-one thousand five hundred
    and twenty-four point four zero rupees" on a call, and the figure spoken is never
    larger than the figure recorded.
    """
    return in_words(int(amount)) + " rupees"


def ordinal(day: int) -> str:
    """Return a day of the month as an ordinal word: first, twenty-first, thirtieth.

    Only the last word takes the ending, which is what makes "twenty-first" rather
    than "twenty-oneth".
    """
    head, _, tail = _under_hundred(day).rpartition("-")
    if tail in _ORDINALS:
        ending = _ORDINALS[tail]
    elif tail.endswith("y"):
        ending = tail[:-1] + "ieth"
    else:
        ending = tail + "th"
    return (head + "-" if head else "") + ending


def spoken_date(day: date) -> str:
    """Return a date as it is said aloud: 'September twenty-first'."""
    return _MONTHS[day.month - 1] + " " + ordinal(day.day)
