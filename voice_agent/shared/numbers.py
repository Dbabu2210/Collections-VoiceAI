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

from datetime import date, time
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


def _groups(value: int) -> List[str]:
    """Return one phrase per Indian grouping, largest first."""
    if value < 0:
        raise ValueError("Spoken amounts are never negative")
    if value < 1000:
        return [_under_thousand(value)]
    parts: List[str] = []
    crore, value = divmod(value, 10_000_000)
    lakh, value = divmod(value, 100_000)
    thousand, rest = divmod(value, 1000)
    # Plural past one - "two lakhs", "three crores" - which is how a caller says the
    # figure. "two lakh" read flat, and the Tamil "லட்சம்" in an English figure worse.
    if crore:
        parts.append(" ".join(_groups(crore)) + (" crore" if crore == 1 else " crores"))
    if lakh:
        parts.append(_under_thousand(lakh) + (" lakh" if lakh == 1 else " lakhs"))
    if thousand:
        parts.append(_under_thousand(thousand) + " thousand")
    if rest:
        parts.append(_under_thousand(rest))
    return parts


def in_words(value: int) -> str:
    """Return an integer in Indian-system English words: crore, lakh, thousand.

    "One lakh three thousand five hundred and fifty-eight", not "one hundred and three
    thousand": the customer is in India and the grouping they expect is the local one.
    """
    return " ".join(_groups(value))


def grouped_words(value: int) -> str:
    """Return the same words with a comma between each group.

    A six-figure balance said in one breath - "two lakhs twenty-seven thousand eight
    hundred and seventy-seven" - is a wall of words the customer has to unpick while
    the voice carries on. The commas are pauses to the synthesizer, so the figure
    arrives in the three pieces a person would actually say it in.
    """
    return ", ".join(_groups(value))


def rupees(amount: Decimal) -> str:
    """Return a rupee figure as spoken words, without the paise.

    Paise are dropped, not rounded up: nobody says "twenty-one thousand five hundred
    and twenty-four point four zero rupees" on a call, and the figure spoken is never
    larger than the figure recorded.
    """
    return in_words(int(amount)) + " rupees"


def spoken_rupees(amount: Decimal) -> str:
    """Return a rupee figure as words with the grouping pauses, without the paise."""
    return grouped_words(int(amount)) + " rupees"


def overdue_phrase(days: int) -> str:
    """Return how long the account has been overdue, the way a person would say it.

    The allocation file holds accounts at 2029, 6392 and 6900 days past due, and
    "six thousand, three hundred and ninety-two days overdue" is not a sentence
    anybody says or hears. Past a couple of months the unit changes: months, then
    years. The figure is rounded and hedged - "about", "more than" - because a
    rounded number stated as exact is the one kind of imprecision that matters here.
    """
    if days < 0:
        raise ValueError("An overdue period is never negative")
    if days < 60:
        return in_words(days) + " days"
    if days < 730:
        return "about " + in_words(round(days / 30)) + " months"
    return "more than " + in_words(days // 365) + " years"


def balance_phrase(amount: Decimal, language: str) -> str:
    """Return the whole "you owe this much" phrase, in the language of the call.

    The Tamil half is deliberately code-mixed. "நிலுவை இருக்கு" is the dictionary
    sentence; what a customer says, and what a collections agent says back, is
    "balance இருக்கு" with the figure in English number words in front of it. Written
    Tamil here is what makes the agent sound like a letter being read out.
    """
    if language == "ta-IN":
        return spoken_rupees(amount) + " balance இருக்கு"
    return spoken_rupees(amount) + " outstanding"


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


def clock_words(hour: int, minute: int) -> str:
    """Return a clock time as it is said aloud, without the part of the day: 'ten thirty'.

    "10.30" handed to the voice is read as a decimal, which is what a live call said
    when it offered a callback window. "ten thirty" is what a person says, in an
    English sentence and inside a Tamil one alike.
    """
    words = _under_hundred(hour % 12 or 12)
    if minute:
        words += " " + ("oh " + _ONES[minute] if minute < 10 else _under_hundred(minute))
    return words


def spoken_time(moment: time) -> str:
    """Return a time of day the way it is said on a call: 'eleven o'clock in the morning'.

    The part of the day stands in for the twenty-four-hour clock, so nobody hears
    "nineteen hundred" or has to work out which seven was meant. A whole hour carries
    "o'clock", as the Tamil lines do; a time with minutes is 'ten thirty in the morning'.
    """
    if moment.hour == 12 and moment.minute == 0:
        return "twelve noon"
    if moment.hour < 5 or moment.hour >= 21:
        part = "at night"
    elif moment.hour < 12:
        part = "in the morning"
    elif moment.hour < 17:
        part = "in the afternoon"
    else:
        part = "in the evening"
    said = clock_words(moment.hour, moment.minute)
    if not moment.minute:
        said += " o'clock"
    return said + " " + part
