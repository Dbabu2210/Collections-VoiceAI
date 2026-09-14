"""Which language the agent replies in, decided once and used by both stacks.

A live call flipped between Tamil and English thirteen times, because every utterance's
ASR language label overwrote the session language and the caller was code-mixing every
sentence. Worse, when the caller asked for English the agent stayed in Tamil: the
request patterns only matched "speak in English" word order, so "English-ல சொல்லுங்க"
and "can you repeat that in English" matched nothing at all.

The decision is now three tiers, highest first:

1. **An explicit request wins and pins.** Once the customer has asked for a language,
   nothing automatic changes it again - only another explicit request. This is the tier
   that was missing, and it is the one customers actually notice.
2. **Script, not the ASR label.** Sarvam's codemix mode returns Tamil in Tamil script
   and English in Latin, so counting letters says what was really spoken. The caller's
   first clear turn settles the language at once - that is them telling you how this
   call will go, and waiting a turn to follow them would be rude.
3. **After that, two consecutive turns to change it.** Recognition splits a code-mixer
   into fragments that are each unambiguous on their own, and following every fragment
   is what produced the thirteen flips. A caller who mixes wants the agent to mix, not
   to switch languages at them, so one clear fragment is never enough on its own. A
   whole sentence is not a fragment, though: a long, clear turn switches at once.

Short utterances never decide anything: "Yeah", "சரி", "hmm" carry no signal.
"""

import re
from typing import Optional, Tuple

from voice_agent.shared.models import CallSession, Transcript

SUPPORTED_LANGUAGES = frozenset(
    {
        "en-IN",
        "hi-IN",
        "bn-IN",
        "kn-IN",
        "ml-IN",
        "mr-IN",
        "od-IN",
        "pa-IN",
        "ta-IN",
        "te-IN",
        "gu-IN",
    }
)

LANGUAGE_NAMES = {
    "en-IN": "English",
    "hi-IN": "Hindi (हिन्दी)",
    "bn-IN": "Bengali (বাংলা)",
    "kn-IN": "Kannada (ಕನ್ನಡ)",
    "ml-IN": "Malayalam (മലയാളം)",
    "mr-IN": "Marathi (मराठी)",
    "od-IN": "Odia (ଓଡ଼ିଆ)",
    "pa-IN": "Punjabi (ਪੰਜਾਬੀ)",
    "ta-IN": "Tamil (தமிழ்)",
    "te-IN": "Telugu (తెలుగు)",
    "gu-IN": "Gujarati (ગુજરાતી)",
}

# An utterance shorter than this in letters cannot identify a language. "Yeah", "um"
# and "சரி" must never flip a call.
MIN_DETECTION_LETTERS = 12
# Share of letters in one script that switches the reply language on this turn alone.
STRONG_MAJORITY = 0.85
# A softer majority only counts when the following turn agrees with it.
WEAK_MAJORITY = 0.65
CONSECUTIVE_WEAK_TURNS = 2
# A decisive turn at least this long switches even after the language has settled. The
# two-turn rule is for recognition fragments, and a sentence this long is the caller
# changing language. A live call went back to Tamil for its last turn - yes, and what
# happens if I don't pay - and was answered in English, because the second turn never
# came. At 40 the recorded thirteen-flip call switches eight times again; at 50, six.
SENTENCE_LETTERS = 50

_TAMIL = re.compile(r"[஀-௿]")
_LATIN = re.compile(r"[A-Za-z]")
# Said inside Tamil sentences all the time, in Latin letters: "ஆமா sir சொல்லுங்க sir"
# counted a third English. They say nothing about which language is being spoken.
_HONORIFICS = re.compile(r"\b(?:sir|madam|mam|ma'am|ok|okay)\b", re.I)

# Naming a language is not asking for it: "my English is bad" is not a request. A
# request pairs the name with an instruction, a postposition, or a bare "please".
_NAMES = {
    "en-IN": r"(?:english|ஆங்கில\w*|இங்கிலீஷ்|inglish|englis)",
    "ta-IN": r"(?:tamil|தமிழ்?\w*|thamizh|tamizh)",
}
_ASKING = (
    r"(?:speak|talk|say|tell|repeat|explain|switch|change|continue|reply|answer|"
    r"convert|translate|please|kindly|can you|could you|"
    r"சொல்|பேச|மாற்ற|திரும்ப|கூற|புரிய)"
)
# "in English", "English-ல", "English la" - the postposition alone is the whole request.
_POSTPOSITION = r"[-\s]?(?:ல|இல்|ில்|la|le)\b"


def _in_language(name: str) -> str:
    """Return a pattern matching the language name carried by a postposition."""
    return r"\bin\s+" + name + r"|" + name + _POSTPOSITION


def language_name(code: str) -> str:
    """Return a speakable language name for a BCP-47 code, falling back to the code."""
    return LANGUAGE_NAMES.get(code, code)


def requested_language(text: str, current: Optional[str] = None) -> Optional[str]:
    """Return the language the customer explicitly asked for, or None.

    Deliberately generous about word order and script, because the phrasings that
    failed on a live call were ordinary ones: "can you repeat that in English",
    "English-ல சொல்லுங்க", "in Tamil please".

    A caller who names both languages in one breath is complaining about one and
    asking for the other. "Madam தமிழ்ல பேசுங்க ... எதுக்கு English-ல பேசிட்டு
    இருக்கீங்க" - speak Tamil, why are you speaking English - names Tamil first and
    English second, and dictionary order alone used to answer English: the language
    being complained about, which then pinned the call to it for good.

    Nobody asks for the language they are already being spoken to in, so `current`
    settles it. Pass the language the agent was using *before* this turn; passing the
    already-updated one would read the same sentence back the other way round.
    """
    found = []
    for code, name in _NAMES.items():
        if not re.search(name, text, re.I):
            continue
        if re.search(_ASKING, text, re.I) or re.search(_in_language(name), text, re.I):
            found.append(code)
    if not found:
        return None
    if len(found) > 1 and current in found:
        return next(code for code in found if code != current)
    return found[0]


def letter_counts(text: str) -> Tuple[int, int]:
    """Return how many Tamil and Latin letters the text holds.

    Punctuation, digits and whitespace are ignored: "50,000" belongs to neither
    language and counting it would make a rupee figure look like English.
    """
    return len(_TAMIL.findall(text)), len(_LATIN.findall(text))


def script_language(text: str) -> Tuple[Optional[str], bool]:
    """Return the language the script suggests and whether the majority is decisive.

    Returns:
        tuple: A supported language code or None, and True when one script holds a
        strong enough majority to switch on this turn alone.
    """
    tamil, latin = letter_counts(_HONORIFICS.sub(" ", text))
    total = tamil + latin
    if total < MIN_DETECTION_LETTERS:
        return None, False
    share = tamil / total
    if share >= STRONG_MAJORITY:
        return "ta-IN", True
    if share <= 1 - STRONG_MAJORITY:
        return "en-IN", True
    if share >= WEAK_MAJORITY:
        return "ta-IN", False
    if share <= 1 - WEAK_MAJORITY:
        return "en-IN", False
    return None, False


def select_language(
    session: CallSession,
    detected: Optional[str],
    confidence: Optional[float] = None,
    pin: bool = False,
) -> None:
    """Apply a supported, confident language signal to one session only.

    `pin` marks the choice as the customer's own, after which automatic detection is
    not allowed to change it. Unknown, unsupported, or explicitly low-confidence
    detections preserve the previous language.
    """
    if detected not in SUPPORTED_LANGUAGES or (confidence is not None and confidence < 0.6):
        return
    if pin:
        session.language_pinned = True
    session.language_pending = ""
    session.language_pending_turns = 0
    if detected and detected != session.language:
        session.language = detected
        session.language_history.append(detected)


def apply_transcript_language(session: CallSession, transcript: Transcript) -> None:
    """Decide this turn's reply language from what the customer actually said.

    An explicit request is honored and pinned whatever the script says, because a
    customer asking for English in a Tamil sentence means English.
    """
    text = transcript.text.strip()
    # Read before anything below can change it: this is the language being complained
    # about when the caller names two.
    asked = requested_language(text, session.language)
    if asked is not None:
        select_language(session, asked, pin=True)
        return
    if session.language_pinned:
        return
    tamil, latin = letter_counts(text)
    if tamil + latin == 0 and len(text) >= MIN_DETECTION_LETTERS:
        # Neither script appears, so this is a language whose letters cannot be
        # counted here - Hindi, Telugu. The recognizer's label is all there is.
        select_language(session, transcript.language, transcript.language_confidence)
        return
    evidence, decisive = script_language(text)
    if evidence is None:
        # Genuinely mixed, or too short to tell. Both mean: change nothing.
        return
    if evidence == session.language:
        # The caller has spoken the current language clearly, which settles it.
        session.language_settled = session.language_settled or decisive
        session.language_pending = ""
        session.language_pending_turns = 0
        return
    if decisive and (
        not session.language_settled
        or sum(letter_counts(_HONORIFICS.sub(" ", text))) >= SENTENCE_LETTERS
    ):
        # Nothing has been established yet, so this is the caller choosing the language,
        # or it is a whole sentence, which is the caller changing it.
        session.language_settled = True
        select_language(session, evidence)
        return
    if session.language_pending == evidence:
        session.language_pending_turns += 1
    else:
        session.language_pending = evidence
        session.language_pending_turns = 1
    if session.language_pending_turns >= CONSECUTIVE_WEAK_TURNS:
        session.language_settled = True
        select_language(session, evidence)
