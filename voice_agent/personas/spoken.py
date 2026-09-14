"""The lines the agent speaks verbatim, in each supported language.

Two of them never pass through the model, because both are compliance text rather
than conversation:

**The opening.** TRAI's rules for a commercial call require the customer to hear who
is calling, that it is an artificial agent, on whose behalf, and what it is about,
before anything else is discussed - and, on a collections call, that they are the
account holder before a single figure is mentioned. Generating that from a prompt
means it changes wording every call and occasionally drops the disclosure entirely,
so it is built here from the customer's own record and spoken as written.

**The wrong-number close.** When the person on the line is not the customer, the only
correct turn is an apology and goodbye. Nothing is confirmed, nothing is asked, and no
digits are read to a stranger, so there is nothing for a model to decide.

The Tamil versions are code-mixed on purpose. "call பண்ற AI assistant" is what a Tamil
speaker says; the literary form of the same sentence is nobody's telephone voice.
"""

from typing import Optional

from voice_agent.personas.models import AccountEvidence

# Configurable at the composition root, but named here so both stacks and the tests
# agree on who the customer is being introduced to. Every caller of `opening_line`
# defaults to this one spelling: three copies of the name in three modules is how a
# call went out introducing itself as somebody else.
# It goes with the male `aditya` voice in `Settings.speaker`: change the two together.
AGENT_NAME = "Aditya"

# Spoken when the record names the customer, which is the normal case for an
# allocation file. `{name}` greets them, `{formal}` asks the identity question with
# the honorific when the record carries one.
NAMED_OPENINGS = {
    "ta-IN": (
        "Hi {name}, நான் {agent}, {bank} சார்பா call பண்ற AI assistant. "
        "உங்க {subject} பத்தி கொஞ்சம் பேசணும். நான் {formal} கிட்ட தான் பேசுறேனா?"
    ),
    "en-IN": (
        "Hi {name}, I'm {agent}, an AI assistant calling on behalf of {bank} "
        "about your {subject}. Am I speaking with {formal}?"
    ),
}

# The fallback for a record with no name: the disclosures still have to be made, so
# only the greeting and the identity question are dropped.
OPENINGS = {
    "ta-IN": (
        "வணக்கம்! நான் {agent}, {bank} சார்பா call பண்ற AI assistant. "
        "உங்க {subject} பத்தி கொஞ்சம் பேசணும், இப்ப நேரம் இருக்கா?"
    ),
    "en-IN": (
        "Hello! I'm {agent}, an AI assistant calling on behalf of {bank} "
        "about your {subject}. Is now a good time to talk?"
    ),
}

# Said and then the call ends. "sorry" and "thanks" are English in both, because
# that is how both are said on a Tamil phone call, and the Tamil line keeps நன்றி
# alongside so the thanks lands in the customer's own language too.
WRONG_NUMBER_CLOSE = {
    "ta-IN": "ஓ, அப்படியா... sorry, நான் தப்பா call பண்ணிட்டேன். உங்க நேரத்துக்கு thanks, நன்றி!",
    "en-IN": "Oh, I see... I'm sorry, that's my mistake. Thanks for your time!",
}

# Spoken when the caller has said nothing for a while and nothing is playing: a person
# on a call asks whether the other side is still there rather than sitting in silence.
# Both languages in one line, the call's own first, because silence says nothing about
# which one the caller will answer in. Each check-in is worded differently, since the
# same sentence twice is what makes a call sound automated. No name: whoever is on the
# line may not be the customer, and a check-in is not the place to find out.
CHECK_INS = (
    {
        "ta-IN": "Hello, call-ல இருக்கீங்களா நீங்க? Are you still on the call?",
        "en-IN": "Hello, are you still on the call? call-ல இருக்கீங்களா நீங்க?",
    },
    {
        "ta-IN": "Hello, நான் பேசுறது கேக்குதா? Can you hear me?",
        "en-IN": "Hello, can you hear me? நான் பேசுறது கேக்குதா?",
    },
)

# Said after the last check-in goes unanswered, and then the call ends.
NO_ANSWER_CLOSE = {
    "ta-IN": (
        "உங்க குரல் கேக்கல, அப்புறம் திரும்ப call பண்றோம். "
        "I can't hear you, so we'll try again later. நன்றி!"
    ),
    "en-IN": (
        "I can't hear you, so we'll try again later. "
        "உங்க குரல் கேக்கல, அப்புறம் திரும்ப call பண்றோம். Thank you!"
    ),
}

# Said once a promise is confirmed and noted, and then the call ends. A live call that
# had nothing fixed to say here said "note பண்ணிக்கிட்டேன்" three times, asked whether
# the customer needed anything else, and never hung up.
PROMISE_NOTED_CLOSE = {
    "ta-IN": "note பண்ணிட்டேன். உங்க நேரத்துக்கு நன்றி, take care!",
    "en-IN": "Done, I've noted it. Thanks for your time, take care!",
}


def check_in_line(attempt: int, language: str) -> str:
    """Return the check-in for this attempt (from zero), in the call's language."""
    lines = CHECK_INS[min(attempt, len(CHECK_INS) - 1)]
    return lines.get(language) or lines["en-IN"]


def is_check_in(text: str) -> bool:
    """Return whether a recorded agent line is one of the check-ins above."""
    return any(text in lines.values() for lines in CHECK_INS)


def spoken_digits(tail: Optional[str]) -> Optional[str]:
    """Return the four digits spaced out, so the voice says them one at a time.

    Unspaced, "4274" is synthesized as "four thousand two hundred and seventy-four",
    which is a quantity, not the end of a card number.
    """
    return " ".join(tail) if tail else None


def account_subject(evidence: AccountEvidence) -> str:
    """Return what the call is about, named the way the customer would name it.

    "credit card ending 4 2 7 4" is recognizable; "account" alone leaves a customer
    with a card and a loan guessing which one this is. The phrase is English in both
    languages, because "credit card" and "ending" are what a Tamil speaker says too.
    """
    profile = evidence.customer
    product = (profile.product if profile else None) or "account"
    tail = spoken_digits(profile.account_tail if profile else None) or spoken_digits(
        evidence.last_four
    )
    return product + " ending " + tail if tail else product


def opening_line(evidence: AccountEvidence, language: str, agent_name: str = AGENT_NAME) -> str:
    """Return the greeting for this account, in this language.

    Falls back to the unnamed opening when the record has no customer on it, and to
    English when the language has no written opening yet: an English disclosure is
    still a disclosure, whereas a missing greeting is a call that opens with silence.
    """
    profile = evidence.customer
    templates = NAMED_OPENINGS if profile is not None else OPENINGS
    template = templates.get(language) or templates["en-IN"]
    return template.format(
        name=profile.spoken_name if profile else "",
        formal=profile.formal_name if profile else "",
        agent=agent_name,
        bank=evidence.bank_name,
        subject=account_subject(evidence),
    )
