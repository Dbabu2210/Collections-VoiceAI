"""Rewrite what the Tamil voice says wrong, and what a Tamil customer never says.

Tamil replies are code-mixed on purpose: "account", "payment" and "phone" are how
people actually speak, and bulbul says them correctly. Formal English words are a
different case. "colleague" arrived in a Tamil sentence as Latin script and came out
mangled, and a customer who cannot parse the word cannot follow the sentence.

The fix is a substitution, not a phonetic respelling: the Tamil word is what a Tamil
speaker would say anyway, and it is pronounced correctly by construction. The prompt
also asks for the Tamil word; this is the guarantee for when the model uses the
English one regardless.

The money vocabulary runs the other way, for the same reason. "நிலுவை இருக்கு" is
correct Tamil and no customer says it; they say "balance இருக்கு". A model asked for
spoken Tamil still reaches for the dictionary word for money often enough that the
prompt rule needs a backstop, so the formal noun is swapped for the English one people
actually use. The Tamil grammar around it is left exactly as written - only the noun
moves - and a case ending on the replaced word is dropped, because "balance கட்டணும்"
is how the sentence is said anyway.

Digits are the third case, and they are rewritten in either language. "10.30" is
voiced as a decimal and "14th" as a figure with a suffix, so a clock time or a day of
the month the model wrote in digits becomes the English words `numbers.py` uses for
every other figure the customer hears.

Keep both tables short. Every entry is a word observed being mispronounced or a money
word nobody says aloud, not a translation exercise: substituting the rest of the
code-mix vocabulary would make the agent sound like a textbook rather than a person.
"""

import re
from typing import Sequence, Tuple

from voice_agent.shared.numbers import clock_words, ordinal

# Longest forms first: "colleagues" must not be matched as "colleague" plus a stray s.
_TAMIL_SPEECH: Sequence[Tuple[re.Pattern[str], str]] = (
    (re.compile(r"\bcolleagues\b", re.I), "சக ஊழியர்கள்"),
    (re.compile(r"\bcolleague\b", re.I), "சக ஊழியர்"),
    (re.compile(r"\bspecialists\b", re.I), "நிபுணர்கள்"),
    (re.compile(r"\bspecialist\b", re.I), "நிபுணர்"),
)

# The case endings a Tamil noun carries, dropped along with the noun they sit on.
# Only the markers: "-உம்" (and, also) is left alone, because eating it changes what
# the sentence means rather than which word it uses.
_ENDINGS = r"(?:த்|யை|யில்|யின்|யிலிருந்து|யாக|யா|ய|ை|ில்|ின்|ிலிருந்து|ுக்கு|க்கு|ா)?"


def _money(*forms: str) -> str:
    """Return a pattern matching any spelling of one money word with its ending."""
    return r"(?:" + "|".join(forms) + r")" + _ENDINGS


# Compound forms first, so "கடன் அட்டை" becomes "credit card" and not "loan அட்டை".
_TAMIL_MONEY: Sequence[Tuple[re.Pattern[str], str]] = (
    (re.compile(_money("கடன் அட்டை", "கடன்அட்டை")), "credit card"),
    (re.compile(_money("நிலுவைத் தொகை", "நிலுவை தொகை", "நிலுவை", "இருப்பு")), "balance"),
    (re.compile(_money("குறைந்தபட்ச தொகை")), "minimum due"),
    (re.compile(_money("தொகை")), "amount"),
    (re.compile(_money("கணக்கு")), "account"),
    (re.compile(_money("வட்டி")), "interest"),
    (re.compile(_money("அசல்")), "principal"),
    (re.compile(_money("அபராதம்")), "penalty"),
    (re.compile(_money("கட்டணம்", "கட்டணங்கள்")), "charges"),
    (re.compile(_money("பரிவர்த்தனை")), "transaction"),
    (re.compile(_money("தவணை")), "EMI"),
    (re.compile(_money("கடன்")), "loan"),
)


# "எத்தனை" counts things - days, times, EMIs - and money is not counted, it is measured:
# a Tamil speaker asks "எவ்வளவு". A live call asked "எத்தன amount இப்போ கட்ட முடியும்?"
# and "இதுல எத்தன part இப்போ கட்ட முடியும்?" with "எவ்வளவு கட்ட முடியும்?" written in its
# own prompt, so the prompt alone does not hold. Only the question word in front of a
# money noun is rewritten; "எத்தனை நாள்" and "எத்தனை EMI" are right as they are.
# Tamil vowel signs are not word characters to `re`, so the boundary is spelled out.
_HOW_MANY = r"(?<![஀-௿])எத்தனை?"
_TAMIL_QUANTITY: Sequence[Tuple[re.Pattern[str], str]] = (
    # "எத்தன part" is "how much of it", and "எவ்வளவு part" is not said: the noun goes.
    (re.compile(_HOW_MANY + r"\s+part(?:-[஀-௿]+)?(?![A-Za-z])", re.I), "எவ்வளவு"),
    (
        re.compile(_HOW_MANY + r"(?=\s+(?:amount|balance|rupees?|payment|ரூபா|பணம்))", re.I),
        "எவ்வளவு",
    ),
)


# A Tamil ending left touching the substituted English word - "accountல" - is right,
# but only with the hyphen that code-mixed Tamil is written with: "account-ல".
_JOINED = re.compile(r"([A-Za-z])([\u0b80-\u0bff])")


# A clock time or a day of the month in digits, and never a piece of a longer figure:
# not "112.30", not "2,77,000.00".
_CLOCK = re.compile(r"(?<![\d:])(?<!\d[.,])([01]?\d|2[0-3])[:.]([0-5]\d)(?![\d:]|[.,]\d)")
_ORDINAL = re.compile(r"\b(3[01]|[12]\d|[1-9])(?:st|nd|rd|th)\b", re.I)
# Money is the one figure that looks like a clock: "₹9.30", "Rs 11.45", "1.30 lakh".
# Read as a time it would put a different figure in front of the customer, so a match
# with a currency on either side is left exactly as written.
_MONEY_BEFORE = re.compile(r"(?:₹|\brs\.?|\binr)\s*$", re.I)
_MONEY_AFTER = re.compile(r"\s*(?:lakh|crore|rupee|thousand|ரூபா|%)", re.I)


def _clock(match: re.Match[str]) -> str:
    """Return a digit clock time in words, or the figure untouched when it is money."""
    before, after = match.string[: match.start()], match.string[match.end() :]
    if _MONEY_BEFORE.search(before[-6:]) or _MONEY_AFTER.match(after):
        return match.group(0)
    return clock_words(int(match.group(1)), int(match.group(2)))


def for_speech(text: str, language: str) -> str:
    """Return the text as it should be voiced in this language.

    Applied to what is spoken, recorded, and shown, so the transcript stays a record
    of what the customer actually heard rather than what the model first wrote.
    """
    text = _CLOCK.sub(_clock, text)
    text = _ORDINAL.sub(lambda match: ordinal(int(match.group(1))), text)
    if language != "ta-IN":
        return text
    # The quantity rule runs after the money nouns, so "எத்தனை தொகை" has already become
    # "எத்தனை amount" by the time it is looked for.
    for pattern, replacement in (*_TAMIL_SPEECH, *_TAMIL_MONEY, *_TAMIL_QUANTITY):
        text = pattern.sub(replacement, text)
    return _JOINED.sub(r"\1-\2", text)
