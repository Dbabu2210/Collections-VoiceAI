"""Rewrite words the Tamil voice mispronounces, just before they are spoken.

Tamil replies are code-mixed on purpose: "account", "payment" and "phone" are how
people actually speak, and bulbul says them correctly. Formal English words are a
different case. "colleague" arrived in a Tamil sentence as Latin script and came out
mangled, and a customer who cannot parse the word cannot follow the sentence.

The fix is a substitution, not a phonetic respelling: the Tamil word is what a Tamil
speaker would say anyway, and it is pronounced correctly by construction. The prompt
also asks for the Tamil word; this is the guarantee for when the model uses the
English one regardless.

Keep this table short. Every entry is a word observed being mispronounced, not a
translation exercise: substituting common code-mix vocabulary would make the agent
sound like a textbook rather than a person.
"""

import re
from typing import Sequence, Tuple

# Longest forms first: "colleagues" must not be matched as "colleague" plus a stray s.
_TAMIL_SPEECH: Sequence[Tuple[re.Pattern[str], str]] = (
    (re.compile(r"\bcolleagues\b", re.I), "சக ஊழியர்கள்"),
    (re.compile(r"\bcolleague\b", re.I), "சக ஊழியர்"),
    (re.compile(r"\bspecialists\b", re.I), "நிபுணர்கள்"),
    (re.compile(r"\bspecialist\b", re.I), "நிபுணர்"),
)


def for_speech(text: str, language: str) -> str:
    """Return the text as it should be voiced in this language.

    Applied to what is spoken, recorded, and shown, so the transcript stays a record
    of what the customer actually heard rather than what the model first wrote.
    """
    if language != "ta-IN":
        return text
    for pattern, replacement in _TAMIL_SPEECH:
        text = pattern.sub(replacement, text)
    return text
