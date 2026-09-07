"""Call-time awareness: what day it is now, and when a callback may be placed.

The agent has no clock unless one is given to it. Without this module a model asked
"can you call me on Monday?" has no idea which date that is, and will happily agree to
a Sunday, because nothing in its context says today is Saturday.

Two things live here and nowhere else:

- The IST wall clock rendered as a prompt block, so every turn knows the date, the
  weekday, and the hour the customer is living in.
- The calling window itself - working days, business hours - as a validator that runs
  in Python before `schedule_callback` executes. The prompt describes the window; this
  function enforces it, because a model that misreads a weekday must not be able to
  book a Sunday call.

Public holidays are not modelled. Only Saturday and Sunday are excluded, so a callback
this module accepts may still land on a regional holiday.
"""

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Optional, Tuple
from zoneinfo import ZoneInfo

# The customer's wall clock, not the server's. Every date the agent says out loud and
# every callback it books is resolved here.
IST = ZoneInfo("Asia/Kolkata")

# Working hours for an outbound collections call. Deliberately conservative: an early
# or late call is a complaint, not a contact.
BUSINESS_START = time(10, 0)
BUSINESS_END = time(19, 0)

# Saturday and Sunday, as `date.weekday()` numbers them.
WEEKEND = frozenset({5, 6})

_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def now_ist() -> datetime:
    """Return the current instant on the customer's wall clock."""
    return datetime.now(IST)


def is_working_day(day: date) -> bool:
    """Report whether calls may be placed on this date at all."""
    return day.weekday() not in WEEKEND


def next_working_day(day: date) -> date:
    """Return the first working day strictly after `day`."""
    candidate = day + timedelta(days=1)
    while not is_working_day(candidate):
        candidate += timedelta(days=1)
    return candidate


def earliest_slot(moment: datetime) -> datetime:
    """Return the soonest instant at which a callback could legitimately be placed.

    Used for the refusal text, so the model can offer a real alternative instead of
    asking the customer to guess what would be acceptable.
    """
    moment = moment.astimezone(IST)
    if is_working_day(moment.date()):
        if moment.time() < BUSINESS_START:
            return datetime.combine(moment.date(), BUSINESS_START, IST)
        if moment.time() < BUSINESS_END:
            return moment
    return datetime.combine(next_working_day(moment.date()), BUSINESS_START, IST)


def spoken_date(day: date) -> str:
    """Render a date the way the agent should hear it in its own context."""
    return _WEEKDAYS[day.weekday()] + day.strftime(", %d %B %Y").replace(" 0", " ")


@dataclass(frozen=True)
class CallClock:
    """One call's view of the wall clock; built once per turn, never cached globally."""

    now: datetime

    @property
    def today(self) -> date:
        """Return the current IST date, which is what every date phrase resolves against."""
        return self.now.date()

    @property
    def weekday(self) -> str:
        """Return the current weekday name."""
        return _WEEKDAYS[self.today.weekday()]

    @property
    def is_working_day(self) -> bool:
        """Report whether today is a day on which calls may be placed."""
        return is_working_day(self.today)

    def describe(self) -> str:
        """Return the prompt block that gives the model its date, time, and calling window.

        Written as facts plus the one rule that follows from them. The weekend
        exclusion is repeated here because it is the part a model most often loses.
        """
        following = next_working_day(self.today)
        return (
            "\n\n## Right now\n"
            "The customer's local date and time (India, Asia/Kolkata) is "
            + spoken_date(self.today)
            + ", "
            + self.now.strftime("%H:%M")
            + ". Resolve every date the customer mentions - today, tomorrow, next Friday,"
            " the fifteenth - against this, and never guess a date you were not given.\n"
            "- Calls are placed on working days only, Monday to Friday, between "
            + BUSINESS_START.strftime("%H:%M")
            + " and "
            + BUSINESS_END.strftime("%H:%M")
            + ". Saturday and Sunday are never calling days.\n"
            + (
                "- Today is "
                + self.weekday
                + ", which is not a calling day. The next one is "
                + spoken_date(following)
                + ".\n"
                if not self.is_working_day
                else "- The next working day after today is " + spoken_date(following) + ".\n"
            )
            + "- When the customer asks to be called back, agree the day first, then ask what"
            " time of day suits them. A callback without a time is not a callback: 'later',"
            " 'sometime next week' and 'after some days' all need one more question.\n"
            "- If they name a Saturday or a Sunday, do not argue and do not agree. Say that"
            " nobody calls on weekends, offer the nearest working day, and ask what time"
            " on that day works for them."
        )


def clock(now: Optional[datetime] = None) -> CallClock:
    """Return the call clock, defaulting to the real IST instant.

    Injecting `now` is what makes every date-dependent behaviour testable without
    waiting for a Tuesday.
    """
    return CallClock((now or now_ist()).astimezone(IST))


def parse_callback(value: object, now: Optional[datetime] = None) -> Tuple[Optional[datetime], str]:
    """Resolve a requested callback time; return the accepted instant or a refusal.

    Exactly one of the pair is meaningful: a datetime with an empty string when the
    request is placeable, or `None` with the refusal text the model reads as its tool
    result. The refusal always names the next acceptable slot, so the model's next
    sentence can offer something concrete instead of asking again.

    Returns:
        tuple: The accepted aware datetime, or None and the refusal reason.
    """
    moment = clock(now).now
    if not isinstance(value, str) or not value.strip():
        return None, (
            "Refused. No time was given. Ask the customer which day and what time of day "
            "they would like the call, then try again."
        )
    text = value.strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None, (
            "Refused. That is not a date and time I can book. Ask the customer for a "
            "specific day and time of day, then send it as an ISO 8601 date-time."
        )
    # A bare date is a half-answer: the customer named a day but not an hour, and the
    # gap is the single most common reason a callback is missed.
    if "T" not in text and " " not in text:
        return None, (
            "Refused. "
            + spoken_date(parsed.date())
            + " has no time of day. Ask the customer what time on that day suits them, "
            "between "
            + BUSINESS_START.strftime("%H:%M")
            + " and "
            + BUSINESS_END.strftime("%H:%M")
            + "."
        )
    when = (parsed if parsed.tzinfo else parsed.replace(tzinfo=IST)).astimezone(IST)
    alternative = earliest_slot(moment)
    hint = (
        " The earliest we could call is "
        + spoken_date(alternative.date())
        + " at "
        + alternative.strftime("%H:%M")
        + "."
    )
    if when <= moment:
        return None, (
            "Refused. That time has already passed; it is now "
            + moment.strftime("%H:%M")
            + " on "
            + spoken_date(moment.date())
            + ". Ask for a later day and time."
            + hint
        )
    if not is_working_day(when.date()):
        return None, (
            "Refused. That is "
            + spoken_date(when.date())
            + ", and nobody calls at the weekend. Offer "
            + spoken_date(next_working_day(when.date() - timedelta(days=1)))
            + " instead and ask what time on that day suits them."
        )
    if not BUSINESS_START <= when.time() < BUSINESS_END:
        return None, (
            "Refused. "
            + when.strftime("%H:%M")
            + " is outside calling hours, which are "
            + BUSINESS_START.strftime("%H:%M")
            + " to "
            + BUSINESS_END.strftime("%H:%M")
            + ". Ask which time inside that window suits them."
        )
    return when, ""
