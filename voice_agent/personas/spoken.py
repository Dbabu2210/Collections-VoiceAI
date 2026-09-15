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

from typing import Dict, Optional

from voice_agent.personas.models import AccountEvidence

# Configurable at the composition root, but named here so both stacks and the tests
# agree on who the customer is being introduced to. Every caller of `opening_line`
# defaults to this one spelling: three copies of the name in three modules is how a
# call went out introducing itself as somebody else.
# It goes with the male `Rohan` voice in `Settings.speaker`: change the two together.
AGENT_NAME = "Rohan"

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

# Said to a caller who turns abusive, and then the call ends. Nothing is argued with
# and nothing is asked: a person will follow up, which is all this line promises.
ABUSE_CLOSE = {
    "ta-IN": "சரி, எங்க சக ஊழியர் உங்கள contact பண்ணுவாங்க. நன்றி.",
    "en-IN": "Okay, a colleague will get in touch with you. Thank you.",
}

# Said when somebody other than the customer answers for them - a wife, a husband, a
# relative. A recorded call heard "Shankar Dayal-oda பொண்டாட்டிகிட்ட பேசுறீங்க", went on
# calling her Shankar, and told her how long the account had been overdue. These ask
# for the account holder by the name the opening already said, and never by a pronoun
# guessed from it: "அவங்க" is the respectful plural and assumes nothing.
HOLDER_ASK = {
    "ta-IN": "ஓ சரி. {name} இருக்காங்களா? அவங்க கிட்ட கொஞ்சம் phone குடுக்க முடியுமா?",
    "en-IN": "Oh, okay. Is {name} there? Could you pass the phone to {name}?",
}
HOLDER_WAIT = {
    "ta-IN": "சரி, wait பண்றேன்.",
    "en-IN": "Sure, I'll wait.",
}
HOLDER_WHEN = {
    "ta-IN": "சரி. {name}-அ எப்போ call பண்ணா பேச முடியும்?",
    "en-IN": "Okay. When would be a good time to call {name}?",
}

# The callback, arranged in fixed words. Two recorded calls left it to the model: one
# hung up on its own question about the time, and the other told the customer a
# colleague would call on the fifteenth after they had asked for ten days. `{whom}` is
# who gets the call - "உங்கள"/"you", or the account holder's name when somebody else
# answered - and `{day}` and `{time}` are the words for a slot the customer gave or
# agreed to, never one the agent picked and stated as settled. `{day}` names today and
# tomorrow as such - "இன்னைக்கு, Tuesday, September fifteenth" - and the English lines
# take `{on_day}`, which is the same words with "on" in front of any other day.
CALLBACK_ASK = {
    "ta-IN": "சரி. எங்க சக ஊழியர் {whom} திரும்ப call பண்ணுவாங்க. எந்த நாள், என்ன time-ல call பண்ணலாம்?",
    "en-IN": "Okay. A colleague will call {whom} back. Which day, and what time, would suit?",
}
# Said when an answer had nothing usable in it: one concrete slot to say yes or no to.
CALLBACK_ASK_AGAIN = {
    "ta-IN": "ஒரு நாளும் time-உம் சொன்னா போதும். {day}, {time} {whom} call பண்ணலாமா?",
    "en-IN": "Just a day and a time is enough. Could we call {whom} {on_day}, at {time}?",
}
# Whole hours say "o'clock": "eleven-க்கா, five-க்கா" was heard as "eleven ka, five ka".
CALLBACK_TIMES = {
    "ta-IN": "சரி. {day} அன்னைக்கு {whom} காலைல eleven o'clock-ஆ, இல்ல சாயங்காலம் five o'clock-ஆ, எப்போ call பண்ணலாம்?",
    "en-IN": "Okay. Should we call {whom} {on_day}, at eleven o'clock in the morning, or at five o'clock in the evening?",
}
CALLBACK_READ_BACK = {
    "ta-IN": "சரி. {day}, {time} {whom} call பண்ணலாமா?",
    "en-IN": "Okay. So a colleague will call {whom} {on_day}, at {time}. Is that okay?",
}
# `{refused}` is the weekday the customer named. It is filled in, never written into
# the line: a live call told a customer "Weekend-ல call பண்ண மாட்டோம்" about a Tuesday.
CALLBACK_WEEKEND = {
    "ta-IN": "{refused} அன்னைக்கு நாங்க call பண்ண மாட்டோம். {day}, {time} {whom} call பண்ணலாமா?",
    "en-IN": "We don't call on a {refused}. Could we call {whom} {on_day}, at {time} instead?",
}
CALLBACK_WEEKEND_TIMES = {
    "ta-IN": "{refused} அன்னைக்கு நாங்க call பண்ண மாட்டோம். {day} அன்னைக்கு {whom} காலைல eleven o'clock-ஆ, இல்ல சாயங்காலம் five o'clock-ஆ?",
    "en-IN": "We don't call on a {refused}. Should we call {whom} {on_day} instead, at eleven o'clock in the morning, or at five o'clock in the evening?",
}
CALLBACK_HOURS = {
    "ta-IN": "காலைல ten o'clock-ல இருந்து சாயங்காலம் seven o'clock வரைக்கும் தான் call பண்ணுவோம். {day}, {time} {whom} call பண்ணலாமா?",
    "en-IN": "We only call between ten o'clock in the morning and seven o'clock in the evening. Could we call {whom} {on_day}, at {time}?",
}
# "I'll note that down", the sound of it being typed, then the booking said back.
CALLBACK_NOTED = {
    "ta-IN": "சரி, note பண்ணிக்கறேன்.",
    "en-IN": "Okay, I'll note that down.",
}
CALLBACK_BOOKED = {
    "ta-IN": "{day}, {time} எங்க சக ஊழியர் {whom} call பண்ணுவாங்க. நன்றி!",
    "en-IN": "A colleague will call {whom} {on_day}, at {time}. Thank you!",
}
# Nothing was booked, so no day is named: a day here is a promise nobody recorded.
CALLBACK_UNBOOKED = {
    "ta-IN": "சரி, எங்க சக ஊழியர் {whom} திரும்ப call பண்ணுவாங்க. நன்றி!",
    "en-IN": "Okay, a colleague will call {whom} back. Thank you!",
}

# Said once a call, the first time a customer who means to pay asks for more time: what
# the overdue is doing to their CIBIL score, as a fact and never a threat. It goes in front
# of the question asking when a colleague may call, or is handed to the model as the way
# to say it. See `cibil_reminder_due` in `service.py`.
CIBIL_REMINDER = {
    "ta-IN": "புரியுது. ஒன்னு மட்டும் சொல்றேன் - இது already overdue-ல இருக்கறதால உங்க CIBIL score-அ affect பண்ணுது, சீக்கிரம் கட்டினா அது உங்களுக்கு நல்லது.",
    "en-IN": "I understand. Just one thing - since this is already overdue, it is affecting your CIBIL score, so paying it soon is better for you.",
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


def holder_line(lines: Dict[str, str], name: str, language: str) -> str:
    """Return one of the account-holder lines, naming the customer, in the call's language."""
    return (lines.get(language) or lines["en-IN"]).format(name=name)


def callback_line(lines: Dict[str, str], language: str, **words: str) -> str:
    """Return one of the callback lines in the call's language, with its words filled in."""
    return (lines.get(language) or lines["en-IN"]).format(**words)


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
