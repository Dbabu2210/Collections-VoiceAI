"""Callbacks arranged the way promises are: heard, read back, and booked on a yes.

Two recorded calls asked for a callback and booked nothing. In
`output/demo/86616ff05c404aa99929b4824c777596.json` the turn after asking the customer's
wife when he could be reached was already marked the last one, so the call hung up on
its own question about the time. In `output/demo/0ccd274803ce418a8f382f730c1af0a4.json`
the customer said "ஒரு 10 நாள் கழிச்சு கூப்பிடுங்க", the twenty-fourth was parsed, and the
instruction still named the next working day: the customer heard the fifteenth, and a
weekend excuse about a Tuesday. Neither model called `schedule_callback`.

So the slot is read here from what was said and spoken in fixed words. A time the
customer names is booked as they said it, there and then: a later recorded call heard
"11-க்கு கூப்பிடுங்க" and still asked "eleven-க்கு call பண்ணலாமா?" before booking, which is
asking for the same answer twice. Only a slot the call had to choose or move - off a
weekend, into calling hours, past a time already gone - is read back, and booked once
the customer says yes to the line they actually heard. Two kinds of turn end the call: a
booking, and giving up after two answers with nothing usable in them. Every other turn
asks something, and a turn that asks something is never the one to hang up on.
"""

import json
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Dict, Optional

from voice_agent.personas.assessment import affirms, declines_identity, filler_only, stated_day
from voice_agent.personas.models import ConversationState, Guidance, ToolAudit
from voice_agent.personas.scheduling import (
    BUSINESS_END,
    BUSINESS_START,
    IST,
    is_working_day,
    next_working_day,
    parse_callback,
    spoken_day,
    tamil_time,
    weekday_name,
)
from voice_agent.personas.spoken import (
    CALLBACK_ASK,
    CALLBACK_ASK_AGAIN,
    CALLBACK_BOOKED,
    CALLBACK_HOURS,
    CALLBACK_NOTED,
    CALLBACK_READ_BACK,
    CALLBACK_TIMES,
    CALLBACK_UNBOOKED,
    CALLBACK_WEEKEND,
    CALLBACK_WEEKEND_TIMES,
    callback_line,
    is_check_in,
)
from voice_agent.shared.models import CallSession, Role
from voice_agent.shared.numbers import spoken_time
from voice_agent.shared.pronunciation import for_speech

# A callback for a few minutes from now is a call nobody can place.
LEAD = timedelta(minutes=15)
# The two times offered for a day that came with no time, the first of which is booked
# when the answer still has none. The second is used only once the first has passed.
DEFAULT_TIME = time(11, 0)
LATER_TIME = time(17, 0)
# The latest start offered to somebody who asked for a time after calling hours.
LAST_START = time(18, 30)

# What a part of the day means when no hour is said with it.
_PART_TIMES = {
    "morning": time(11, 0),
    "afternoon": time(14, 0),
    "evening": time(17, 0),
    "night": time(20, 0),
}
_PARTS = (
    ("morning", re.compile(r"\bmorning\b|காலை", re.I)),
    ("afternoon", re.compile(r"\bafternoon\b|மதியம்|மத்தியானம்", re.I)),
    ("evening", re.compile(r"\bevening\b|சாயங்கால|சாயந்திர|சாயந்தர|சாய்ங்கால|ஈவினிங்", re.I)),
    ("night", re.compile(r"\bnight\b|ராத்திரி|ராத்ரி|நைட்", re.I)),
)
_HOUR_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "ஒரு": 1, "ஒன்னு": 1, "ரெண்டு": 2, "இரண்டு": 2, "மூணு": 3, "மூன்று": 3, "நாலு": 4,
    "நான்கு": 4, "அஞ்சு": 5, "ஐந்து": 5, "ஆறு": 6, "ஏழு": 7, "எட்டு": 8, "ஒம்பது": 9,
    "ஒன்பது": 9, "பத்து": 10, "பதினொன்னு": 11, "பதினொரு": 11, "பன்னெண்டு": 12,
    "பன்னிரண்டு": 12,
}  # fmt: skip
_HOUR = r"(\d{1,2}|" + "|".join(sorted(map(re.escape, _HOUR_WORDS), key=len, reverse=True)) + r")"
# Not a letter of either script before the figure, so "ten" is never read out of "often".
_START = r"(?<![\w஀-௿.:,₹])"
# "12:30", "10.30", "6.45 pm". The minutes are what make it a clock: "10.5" is not one.
_WITH_MINUTES = re.compile(
    r"(?<![\d.:])([01]?\d|2[0-3])[:.]([0-5]\d)(?![\d.:])(?:\s*([ap])\.?\s?m\b)?", re.I
)
# "10 AM", "5 மணிக்கு", "five o'clock". "மணி நேரம்" is a number of hours, not a clock.
_MARKED = re.compile(
    _START + _HOUR + r"(?![\d஀-௿])\s*(?:([ap])\.?\s?m\b|o'?\s?clock\b|மணி(?!\s*நேர))",
    re.I,
)
# "5-க்கு", "12-க்கா": a bare figure carrying the Tamil "at".
_SUFFIXED = re.compile(r"(?<![\d.:,₹])(\d{1,2})\s?-?\s?(?:க்கு|க்கா)")
# "at 11", "after six": a figure after a word only a time of day takes.
_UNITS = (
    r"(?!\s*(?:days?|weeks?|months?|years?|hours?|hrs?|mins?|minutes?|rupees?|thousand|"
    r"lakhs?|k\b|st\b|nd\b|rd\b|th\b|%|நாள|வார|மாச|மாத|வருஷ|வருட|ஆயிர|லட்ச|ரூபா|மணி\s*நேர))"
)
_PREFIXED = re.compile(
    r"\b(?:at|around|after|by|before|about)\s+" + _HOUR + r"(?![\d\w஀-௿])" + _UNITS,
    re.I,
)
# "காலைல 10", "evening 5": a bare figure, read as an hour only beside a part of the day.
_BARE = re.compile(_START + r"(\d{1,2})(?![\d.:,])" + _UNITS, re.I)
# "in 2 hours", "2 hours-ல", "ஒரு மணி நேரத்துல".
_IN_HOURS = re.compile(
    _START + r"(\d{1,2}|an?|one|two|three|ஒரு|ஒன்னு|ரெண்டு|இரண்டு|மூணு)\s*(?:hours?\b|hrs?\b|மணி\s*நேர)",
    re.I,
)
_HALF_HOUR = re.compile(r"\bhalf an hour\b|அரை\s*மணி\s*நேர", re.I)
# "not today", "நாளைக்கு முடியாது": the day they ruled out, which is not the day they chose.
_RULED_OUT = re.compile(
    r"\bnot\s+(?:today|tomorrow|on\s+\w+day|\w+day)\b"
    r"|(?:இன்னைக்கு|இன்று|நாளைக்கு|நாளை)\s*(?:இல்ல|வேண்டாம்|வேணாம்|முடியாது)",
    re.I,
)
# Any time will do: "எப்போ வேணா", "whenever".
_ANY_TIME = re.compile(
    r"\bany\s*time\b|\bwhenever\b|\bany day\b|\bup to you\b|\byour (?:choice|wish)\b"
    r"|எப்போ?\s*வேணா|எப்போ?\s*வேணும்னாலும்|எந்த\s*(?:time|நேரம்)\S*\s*(?:ஆ\s*)?இருந்தாலும்"
    r"|உங்க\s*இஷ்டம்|உங்களுக்கு\s*வசதி",
    re.I,
)
# No callback at all: "call பண்ணாதீங்க", "I don't want a call back", "வேண்டாம்" on its own.
# A customer who says so wants to talk now, and `service.py` stands the arrangement down
# before this is asked; somebody answering for them is closed with nothing booked, where
# the two times offered would otherwise have booked the first.
_NO_CALLBACK = re.compile(
    r"\b(?:don'?t|do not|no need to|never)\s+call\b"
    r"|\b(?:don'?t|do not)\s+(?:want|need)\s+(?:a\s+|any\s+)?call\s*-?\s*backs?\b"
    r"|\bno\s+need\s+(?:for|of)\s+(?:a\s+)?call\s*-?\s*backs?\b"
    r"|call\s*பண்ணாதீங்க|call\s*பண்ண\s*வே(?:ண்)?டாம்|கூப்பிடாதீங்க|கூப்பிட\s*வே(?:ண்)?டாம்"
    r"|call\s*back\s*வே(?:ண்)?டாம்|^\W*(?:வேண்டாம்|வேணாம்)\W*$",
    re.I,
)


@dataclass(frozen=True)
class Slot:
    """The day and the time of day a turn names, either of which may be missing."""

    day: Optional[date] = None
    time: Optional[time] = None
    # Set for "in two hours": the earliest they can talk, so a time past calling hours
    # moves to the next opening and never to earlier that same evening.
    after: bool = False

    @property
    def usable(self) -> bool:
        """Return whether the turn named a day or a time at all."""
        return self.day is not None or self.time is not None


def _part(text: str) -> Optional[str]:
    """Return the part of the day said first in the text, if any."""
    found = [
        (match.start(), part)
        for part, pattern in _PARTS
        for match in [pattern.search(text)]
        if match
    ]
    return min(found)[1] if found else None


def _hour_value(token: str) -> int:
    return int(token) if token.isdigit() else _HOUR_WORDS[token.lower()]


def _clock(hour: int, minute: int, meridiem: Optional[str], part: Optional[str]) -> Optional[time]:
    """Return the time of day a spoken hour means, from what was said around it.

    "5 மணிக்கு" on its own is five in the evening, because nobody asks to be called at
    five in the morning; "காலைல 10" is ten in the morning because they said so. An hour
    from one to seven with nothing to place it is afternoon or evening, and eight to
    twelve are taken as said.
    """
    if meridiem:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if meridiem.lower() == "p" else 0)
    elif not 1 <= hour <= 23:
        return None
    elif hour < 12 and part in ("afternoon", "evening", "night"):
        hour += 12
    elif hour <= 7 and part != "morning":
        hour += 12
    return time(hour, minute)


def clock_time(text: str) -> Optional[time]:
    """Return the time of day a turn names, or None when it names none."""
    part = _part(text)
    match = _WITH_MINUTES.search(text)
    if match:
        return _clock(int(match.group(1)), int(match.group(2)), match.group(3), part)
    match = _MARKED.search(text)
    if match:
        return _clock(_hour_value(match.group(1)), 0, match.group(2), part)
    match = _PREFIXED.search(text)
    if match:
        return _clock(_hour_value(match.group(1)), 0, None, part)
    match = _SUFFIXED.search(text)
    if match and 1 <= int(match.group(1)) <= 12:
        return _clock(int(match.group(1)), 0, None, part)
    if part is None:
        return None
    match = _BARE.search(text)
    if match and 1 <= int(match.group(1)) <= 12:
        return _clock(int(match.group(1)), 0, None, part)
    return _PART_TIMES[part]


def _half_hour_up(moment: datetime) -> datetime:
    moment = moment.replace(second=0, microsecond=0)
    if moment.minute % 30:
        moment += timedelta(minutes=30 - moment.minute % 30)
    return moment


def _in_hours(text: str, now: datetime) -> Optional[datetime]:
    """Return the instant "in two hours" means, rounded up to the half hour."""
    if _HALF_HOUR.search(text):
        return _half_hour_up(now + timedelta(minutes=30))
    match = _IN_HOURS.search(text)
    if match is None:
        return None
    token = match.group(1).lower()
    count = int(token) if token.isdigit() else _HOUR_WORDS.get(token, 1)
    if not 1 <= count <= 12:
        return None
    return _half_hour_up(now + timedelta(hours=count))


def read_slot(text: str, now: datetime) -> Slot:
    """Return the day and time a turn names for a callback.

    The day is read by the same parser as a payment date. "In two hours" counts only
    when no day was named with it: "1 நாளைக்கு 2 hours-ல" names tomorrow, and two hours
    from now is not a time on tomorrow, so the time is left to be asked. A day already
    gone is never a callback day, however it was said.
    """
    text = _RULED_OUT.sub(" ", text)
    day = stated_day(text, now.date())
    if day is not None and day < now.date():
        day = None
    at = clock_time(text)
    if day is None and at is None:
        later = _in_hours(text, now)
        if later is not None:
            return Slot(later.date(), later.time(), after=True)
    return Slot(day, at)


def indifferent(text: str) -> bool:
    """Return whether the turn says any time will do: "எப்போ வேணா", "whenever"."""
    return bool(_ANY_TIME.search(text))


def declines_callback(text: str) -> bool:
    """Return whether the turn turns down being called back at all."""
    return bool(_NO_CALLBACK.search(text))


# Wanting the conversation now rather than a call later: "you can talk to me", "I don't
# want a call back", "இப்பவே பேசுங்க", "நான் தான்". "Don't call me" is not this: it is
# `_NO_CALLBACK`, and a stop request before that. "I can't talk now" must not match.
_TALK_NOW = re.compile(
    r"\b(?:you can|you may|just|please)\s+(?:talk|speak)\s+(?:to|with)\s+me\b"
    r"|\b(?:talk|speak)\s+(?:to|with)\s+me\s+(?:right\s+)?now\b"
    r"|\b(?:i|we)\s+can\s+(?:talk|speak)\s+(?:right\s+)?now\b"
    r"|\bi(?:'m| am)\s+(?:the\s+(?:same\s+)?(?:person|one)|speaking)\b"
    r"|\b(?:don'?t|do not)\s+(?:want|need)\s+(?:a\s+|any\s+)?call\s*-?\s*backs?\b"
    r"|\bno\s+(?:need\s+(?:for|of)\s+(?:a\s+)?)?call\s*-?\s*backs?\b"
    r"|இப்ப\S*\s*(?:பேசு|பேசலாம்)|நான்\s*தான்|call\s*back\s*வே(?:ண்)?டாம்"
    r"|\bnaan\s*(?:thaan|dhaan|than)\b",
    re.I,
)
# "சொல்லுங்க" and nothing else - go on, I'm listening. "நீங்களே சொல்லுங்க", you pick a
# time, is an answer to the question, so only a turn that is nothing but this counts.
_GO_AHEAD = re.compile(
    r"^\W*(?:(?:sir|சார்)\W*)*(?:சொல்லுங்க|sollunga|solunga)"
    r"(?:\W*(?:சொல்லுங்க|sollunga|solunga|sir|சார்))*\W*$",
    re.I,
)
# A yes to "shall we call on Tuesday at ten?" said by asking for the call itself, unless
# it asks for another time or refuses: "அப்புறம் call பண்ணுங்க", "no, don't".
_CALL_IT = re.compile(r"பண்ணுங்க|கூப்பிடுங்க")
_NOT_THEN = re.compile(
    r"\b(?:no|not|don'?t)\b|இல்ல|வேண்டாம்|வேணாம்|முடியாது|அப்புறம்|வேற", re.I
)


def wants_to_talk_now(text: str) -> bool:
    """Return whether the caller wants to talk now instead of being called back.

    A recorded call asked for a callback on the first line the customer heard, was told
    "No, no, you can talk to me" and then "I don't want a call back. You can talk to me
    right now", read both as answers with no time in them, and closed on "a colleague
    will call you back".
    """
    return bool(_TALK_NOW.search(text) or _GO_AHEAD.match(text))


def agrees(text: str) -> bool:
    """Return whether the turn says yes to a slot read back: "சரி", "பண்ணலாம்", "call பண்ணுங்க"."""
    return affirms(text) or bool(_CALL_IT.search(text) and not _NOT_THEN.search(text))


def whom(language: str, name: Optional[str] = None) -> str:
    """Return who a callback line says gets the call: the customer, or the holder by name."""
    if language == "ta-IN":
        return name + "-அ" if name else "உங்கள"
    return name or "you"


def day_words(day: date, now: datetime, language: str) -> Dict[str, str]:
    """Return the words a callback line says a day in: `day`, and `on_day` for English.

    Today and tomorrow are named as such. A recorded call offered "Tuesday, September
    fifteenth, காலைல ten-க்கு" at seven that Tuesday morning in India, and it was heard as
    a call tomorrow.
    """
    said = spoken_day(day)
    if day == now.date():
        said = ("இன்னைக்கு, " if language == "ta-IN" else "today, ") + said
        return {"day": said, "on_day": said}
    if day == now.date() + timedelta(days=1):
        said = ("நாளைக்கு, " if language == "ta-IN" else "tomorrow, ") + said
        return {"day": said, "on_day": said}
    return {"day": said, "on_day": "on " + said}


def begin(state: ConversationState, line: str = "") -> None:
    """Start arranging a callback, remembering the line that asked for one, if any did."""
    state.arranging_callback = True
    state.callback_asks += 1
    state.callback_unusable = 0
    state.callback_day = None
    state.callback_time = None
    state.callback_offer = None
    state.callback_line = line
    state.callback_kind = "ask"
    state.disposition = "callback_requested"


def ask(state: ConversationState, language: str, name: Optional[str] = None) -> str:
    """Start arranging a callback and return the question that starts it."""
    line = callback_line(CALLBACK_ASK, language, whom=whom(language, name))
    begin(state, line)
    return line


def give_up(state: ConversationState, language: str, name: Optional[str] = None) -> str:
    """End the arrangement without a booking and return the close, which names no day."""
    state.arranging_callback = False
    state.callback_offer = None
    state.callback_kind = "closed"
    state.disposition = "third_party_answered" if state.third_party else "callback_requested"
    line = callback_line(CALLBACK_UNBOOKED, language, whom=whom(language, name))
    state.callback_line = line
    return line


def stand_down(state: ConversationState) -> None:
    """Stop arranging a callback without closing: an offer of money has taken over."""
    state.arranging_callback = False
    state.callback_offer = None
    state.callback_line = ""
    state.callback_kind = ""


def _heard(session: CallSession, line: str) -> bool:
    """Return whether this line is the last thing the agent actually said on the call.

    Asked of the transcript, as `times_said` is: a line that was talked over never
    reaches it, and a yes after a read-back nobody heard is not a yes to that slot. Only
    a booking speaks a second line after the note, and a booking ends the call, so the
    last line is always the one this compares.
    """
    if not line:
        return False
    said = for_speech(line, session.language)
    for message in reversed(session.messages):
        if message.role is Role.ASSISTANT and not is_check_in(message.content):
            return message.content == said
    return False


def _placeable(day: Optional[date], at: time, now: datetime) -> datetime:
    """Return that time on that day, or on the first working day it is still ahead."""
    candidate = day or now.date()
    while not is_working_day(candidate) or datetime.combine(candidate, at, IST) < now + LEAD:
        candidate = next_working_day(candidate)
    return datetime.combine(candidate, at, IST)


def _soonest(now: datetime) -> datetime:
    """Return the first half hour inside calling hours that is far enough ahead."""
    moment = _half_hour_up(now + LEAD)
    if is_working_day(moment.date()) and moment.time() <= LAST_START:
        return max(moment, datetime.combine(moment.date(), BUSINESS_START, IST))
    return datetime.combine(next_working_day(moment.date()), BUSINESS_START, IST)


class CallbackPolicy:
    """Arrange one callback in fixed lines: the day, the time, the read-back, the booking."""

    def guide(
        self, session: CallSession, text: str, now: datetime, name: Optional[str] = None
    ) -> Guidance:
        """Return the next line of the arrangement for this turn.

        `name` is the account holder's, when somebody else answered for them.
        """
        state = session.conversation
        if not state.arranging_callback:
            # They asked for it themselves, with a day or a time in it.
            begin(state)
        if state.callback_day is not None and state.callback_day < now.date():
            # Nothing reads back a day already gone, however it came to be held: a recorded
            # call kept the first of February, found both its times past, and read out the
            # soonest slot instead as though the caller had chosen it.
            state.callback_day = state.callback_time = state.callback_offer = None
        slot = read_slot(text, now)
        heard = _heard(session, state.callback_line)
        if not slot.usable and declines_callback(text):
            return self._close(session, name)
        if state.callback_offer is not None and heard and not slot.usable:
            if agrees(text):
                return self._book(session, state.callback_offer, now, name)
            if declines_identity(text):
                # Not that slot. Ask again, from nothing.
                state.callback_day = state.callback_time = state.callback_offer = None
            return self._unusable(session, now, name)
        answered_times = heard and state.callback_kind == "times"
        new_day = slot.day is not None and slot.day != state.callback_day
        if slot.day is not None:
            state.callback_day = slot.day
        if slot.time is not None:
            state.callback_time = slot.time
        day, at = state.callback_day, state.callback_time
        if day is not None and not is_working_day(day):
            offered = next_working_day(day)
            refused = weekday_name(day)
            state.callback_day = offered
            if at is None:
                return self._ask_times(session, offered, name, now, refused)
            at = min(max(at, BUSINESS_START), LAST_START)
            return self._offer(
                session, _placeable(offered, at, now), CALLBACK_WEEKEND, name, now, refused
            )
        if at is not None and not BUSINESS_START <= at < BUSINESS_END:
            if slot.after and slot.day is not None and at >= BUSINESS_END:
                # "In two hours" at six is eight: the soonest call after that is the next
                # opening, never half past six, which is before they said they are free.
                opening = _placeable(next_working_day(slot.day), BUSINESS_START, now)
                return self._offer(session, opening, CALLBACK_HOURS, name, now)
            edge = BUSINESS_START if at < BUSINESS_START else LAST_START
            return self._offer(session, _placeable(day, edge, now), CALLBACK_HOURS, name, now)
        if at is not None:
            when = _placeable(day, at, now)
            if slot.time is not None and when.date() == (day or now.date()):
                # They named the time and it lands where they said, so it is booked and said
                # once. A recorded call heard "11-க்கு கூப்பிடுங்க" and still asked "காலைல
                # eleven-க்கு call பண்ணலாமா?" before booking: the same answer asked for twice.
                return self._book(session, when, now, name)
            return self._offer(session, when, CALLBACK_READ_BACK, name, now)
        if day is None:
            if not heard and state.callback_line:
                # They talked over the question, so this was not their answer to it.
                return self._say(state, state.callback_line, state.callback_kind)
            return self._unusable(session, now, name)
        if not answered_times or new_day:
            return self._ask_times(session, day, name, now)
        if filler_only(text) and not affirms(text):
            # "hmm" is not an answer, and booking on it is booking a time nobody chose.
            return self._unusable(session, now, name)
        # They were offered two times and gave neither: the first is booked, and said.
        for default in (DEFAULT_TIME, LATER_TIME):
            when = datetime.combine(day, default, IST)
            if when >= now + LEAD:
                return self._book(session, when, now, name)
        return self._offer(session, _soonest(now), CALLBACK_READ_BACK, name, now)

    @staticmethod
    def _say(state: ConversationState, line: str, kind: str, terminal: bool = False) -> Guidance:
        state.callback_line, state.callback_kind = line, kind
        return Guidance("", terminal=terminal, spoken_override=line)

    @staticmethod
    def _words(
        session: CallSession, when: datetime, name: Optional[str], now: datetime
    ) -> Dict[str, str]:
        language = session.language
        return {
            **day_words(when.date(), now, language),
            "time": tamil_time(when.time()) if language == "ta-IN" else spoken_time(when.time()),
            "whom": whom(language, name),
        }

    def _offer(
        self,
        session: CallSession,
        when: datetime,
        lines: Dict[str, str],
        name: Optional[str],
        now: datetime,
        refused: str = "",
    ) -> Guidance:
        """Read one slot back and wait for a yes to it."""
        state = session.conversation
        state.callback_day, state.callback_time, state.callback_offer = when.date(), when.time(), when
        words = self._words(session, when, name, now)
        line = callback_line(lines, session.language, refused=refused, **words)
        return self._say(state, line, "read_back")

    def _ask_times(
        self,
        session: CallSession,
        day: date,
        name: Optional[str],
        now: datetime,
        refused: str = "",
    ) -> Guidance:
        """Offer the two times of day on a day that came with no time."""
        state = session.conversation
        state.callback_offer = None
        lines = CALLBACK_WEEKEND_TIMES if refused else CALLBACK_TIMES
        line = callback_line(
            lines,
            session.language,
            whom=whom(session.language, name),
            refused=refused,
            **day_words(day, now, session.language),
        )
        return self._say(state, line, "times")

    def _unusable(self, session: CallSession, now: datetime, name: Optional[str]) -> Guidance:
        """Ask once more, with something concrete to answer; close on the second time."""
        state = session.conversation
        state.callback_unusable += 1
        if state.callback_unusable >= 2:
            return self._close(session, name)
        if state.callback_offer is not None:
            return self._say(state, state.callback_line, "read_back")
        if state.callback_day is not None:
            return self._ask_times(session, state.callback_day, name, now)
        slot = _placeable(next_working_day(now.date()), DEFAULT_TIME, now)
        return self._offer(session, slot, CALLBACK_ASK_AGAIN, name, now)

    def _close(self, session: CallSession, name: Optional[str]) -> Guidance:
        state = session.conversation
        return self._say(state, give_up(state, session.language, name), "closed", terminal=True)

    def _book(
        self, session: CallSession, slot: datetime, now: datetime, name: Optional[str]
    ) -> Guidance:
        """Book the slot, checked against the calling window exactly as the tool is."""
        state = session.conversation
        when, _ = parse_callback(slot.isoformat(), now)
        if when is None:
            # The time has gone by since it was offered: offer the soonest one instead.
            return self._offer(session, _soonest(now), CALLBACK_READ_BACK, name, now)
        state.callback_booked = when
        state.arranging_callback = False
        state.callback_offer = None
        state.disposition = "callback_scheduled"
        detail = {"when": when.isoformat(), "by": "call policy, after the customer agreed"}
        state.tool_audit.append(ToolAudit("schedule_callback", True, json.dumps(detail)))
        noted = callback_line(CALLBACK_NOTED, session.language)
        state.callback_line, state.callback_kind = noted, "booked"
        words = self._words(session, when, name, now)
        booked = callback_line(CALLBACK_BOOKED, session.language, **words)
        return Guidance("", terminal=True, spoken_override=noted, then_note=booked)
