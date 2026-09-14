"""Where a Tamil sentence may be broken for breath, and where it may not.

English chunking works on punctuation because English punctuates its clauses. Tamil
written by a model does not: the clause is marked by morphology, not by a comma, so
splitting a Tamil reply on `,` `.` `...` the way `SentenceBuffer` does cuts in places
a speaker never pauses. Two of them are audible immediately on a collections call.

**Tamil is verb-final.** "உங்க card-ல 12,500 ரூபாய் balance இருக்கு" ends on the verb,
and everything before it is one intonation unit leaning towards it. A break anywhere
inside - after the amount, after "balance" - leaves the first half hanging on a rising
tone, the synthesizer restarts its prosody, and the customer hears a sentence that was
abandoned and started again. The same holds for the auxiliary: "கட்டி இருக்கீங்க" is
one verb in two words.

**The clause is marked at its end, not its start.** "இன்னைக்கு கட்டலைன்னா late fee
வரும்" carries its "if" as `-ன்னா` on the last word of the conditional clause. That
suffix is the boundary a speaker pauses at, and no punctuation marks it, so the model
writing no comma there is not the model being sloppy - it is how the sentence is
written. Detecting the suffix is what turns a soft maximum from a character count
into a place a person would actually breathe.

So this module answers three questions about two adjacent tokens, and nothing else:
may the left one end a chunk, may the right one start one, and how strong is the break
between them. `boundaries` scans a buffer for every such place; `shape_pauses` adds the
commas the reply should have been written with, so bulbul pauses where the grammar
already does. Neither ever reorders, drops, or rewrites a word: only where the voice
breathes changes, never what it says.

The vocabularies stay short on purpose. Every entry is a word that binds to its
neighbour - a genitive, an auxiliary, a currency unit - not a dictionary of Tamil.
Missing an entry costs a longer chunk; a wrong entry costs a sentence cut in half,
which is the failure this module exists to prevent.
"""

import re
from typing import List, Tuple

# How strong a break is, and therefore what it costs to take it early or late.
TERMINAL, CLAUSE, PAUSE = 3, 2, 1

# Words that open a clause of their own: a break belongs in front of them, never
# behind, because what follows them is the clause they introduce.
_CONNECTIVES = frozenset(
    {
        "ஆனால்",
        "ஆனா",
        "ஆனாலும்",
        "இருந்தாலும்",
        "அதனால்",
        "அதனால",
        "அதனாலே",
        "அதனால்தான்",
        "இதனால்",
        "எனவே",
        "ஆகவே",
        "ஏனென்றால்",
        "ஏனெனில்",
        "ஏன்னா",
        "இல்லைன்னா",
        "இல்லையென்றால்",
        "அப்படின்னா",
        "அப்படியென்றால்",
        "அதுக்கப்புறம்",
        "அதன்பிறகு",
        "அப்புறம்",
        "அதேசமயம்",
        "மேலும்",
    }
)

# Never start a chunk with these: each one completes the word before it. The verbs are
# here for the object-verb pair - "5,000 ரூபாய் கட்டணும்" is one phrase - and the
# postpositions because "உங்க account-ஐ பத்தி" is one phrase for the same reason.
# The "என்ப-" words subordinate the clause behind them: "late fee சேரும் என்பதால"
# is one clause, and its pause goes after it, not in front of it where a
# connective takes its own.
_AUXILIARIES = frozenset(
    {
        "இருக்கு",
        "இருக்கிறது",
        "இருக்கீங்க",
        "இருக்கும்",
        "இருக்கணும்",
        "இருக்கா",
        "இருந்தது",
        "வேண்டும்",
        "வேணும்",
        "முடியும்",
        "முடியாது",
        "கூடாது",
        "போதும்",
        "ஆகும்",
        "ஆச்சு",
        "ஆயிடும்",
        "போச்சு",
        "போகுது",
        "போகும்",
        "விட்டு",
        "விடுங்க",
        "கொள்ளுங்க",
        "கொடுங்க",
        "தாங்க",
        "பண்ணி",
        "பண்ணுங்க",
        "பண்ணனும்",
        "பண்றேன்",
        "செய்யணும்",
        "செய்யுங்க",
        "சொல்லுங்க",
        "கட்டணும்",
        "கட்டுங்க",
        "கட்டலாம்",
        "செலுத்தணும்",
        "அனுப்புங்க",
        "இல்லை",
        "இல்ல",
        "தான்",
        "கூட",
        "மட்டும்",
        "வரை",
        "வரைக்கும்",
        "போல",
        "மாதிரி",
        "பத்தி",
        "பற்றி",
        "மேல",
        "கிட்ட",
        "கிட்டே",
        "என்பதால",
        "என்பதால்",
        "என்பதனால்",
        "என்பது",
        "என்பதை",
        "என்று",
        "என்கிற",
    }
)

# Never end a chunk on these: each one is waiting for the word after it. Mostly
# genitives and determiners, which is what makes "உங்க" and "அந்த" dangerous - both
# end in shapes the verb endings below would otherwise accept.
_BINDERS = frozenset(
    {
        "நீங்க",
        "உங்க",
        "உங்கள்",
        "எங்க",
        "அவங்க",
        "இவங்க",
        "நம்ம",
        "அந்த",
        "இந்த",
        "ஒரு",
        "கொஞ்சம்",
        "இன்னும்",
        "மட்டும்",
        "மற்றும்",
        "தான்",
        "கூட",
        "and",
        "or",
    }
)

# A figure and its unit are one word said aloud, and `numbers.grouped_words` writes an
# amount with commas inside it on purpose - "one lakh, three thousand, five hundred
# and fifty-eight rupees" - so those commas must never be read as chunk boundaries.
_UNITS = frozenset(
    {
        "ரூபாய்",
        "ரூபா",
        "ரூபாய்க்கு",
        "லட்சம்",
        "ஆயிரம்",
        "கோடி",
        "நாள்",
        "நாட்கள்",
        "மாசம்",
        "மாதம்",
        "வருஷம்",
        "மணி",
        "rupees",
        "rupee",
        "rs",
        "lakh",
        "lakhs",
        "crore",
        "crores",
        "thousand",
        "hundred",
        "percent",
        "emi",
    }
)
_NUMBER_WORDS = frozenset(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty "
    "sixty seventy eighty ninety hundred thousand lakh crore and point".split()
)

# The end of a subordinate clause: the conditional `-ன்னா`, the causal `-தால்`, the
# temporal `-ும்போது`. This is the boundary Tamil marks and English punctuates.
_CLAUSE_ENDINGS = (
    "ன்னா",
    "என்றால்",
    "ானால்",
    "ிருந்தா",
    "ிருந்தால்",
    "ும்போது",
    "ப்போது",
    "ததால்",
    "படியால்",
    "ானதால்",
    "பிறகு",
    "இல்லாம",
    "இல்லாமல்",
)
# A finite verb ends a Tamil sentence, so it ends a breath too, punctuation or not.
_FINITE_ENDINGS = (
    "ங்க",
    "றேன்",
    "ேன்",
    "ீங்க",
    "ார்",
    "ாங்க",
    "ோம்",
    "ிறது",
    "ுது",
    "ச்சு",
    "ந்தது",
    "ட்டது",
    "ணும்",
    "ேண்டும்",
    "லாம்",
    "ருக்கு",
    "க்கும்",
    "ும்",
    "ாது",
    "இல்லை",
    "இல்ல",
)
# The conditional endings alone, for the comma a speaker puts after that clause.
_CONDITIONAL_ENDINGS = ("ன்னா", "என்றால்", "ானால்", "ிருந்தா", "ிருந்தால்")

_TOKEN = re.compile(r"\S+")
_EDGES = "\"'“”‘’()[]{}…,.!?;:।"
_TERMINALS = (".", "?", "!", "।")
# Shortest token a suffix rule may fire on: "ஆனா" is a connective, "பண்ணா" is a
# conditional, and only the length tells them apart cheaply.
_MIN_SUFFIX_TOKEN = 5


def _bare(token: str) -> str:
    """Return the token without the punctuation hanging off either end."""
    return token.strip(_EDGES)


def _head(token: str) -> str:
    """Return what a hyphenated English numeral is counted as: twenty-first is twenty."""
    return token.split("-", 1)[0].lower()


def _is_number(token: str) -> bool:
    """Return whether the token carries a figure, in any script."""
    return any(character.isdigit() for character in token)


def _may_start(token: str) -> bool:
    """Return whether a chunk may begin with this token."""
    bare = _bare(token)
    if not bare or bare in _AUXILIARIES or _is_number(bare):
        return False
    return _head(bare) not in _UNITS and _head(bare) not in _NUMBER_WORDS


def _may_end(token: str) -> int:
    """Return how strongly this token can end a chunk, or zero if it cannot."""
    bare = _bare(token)
    if not bare or bare in _BINDERS or bare in _CONNECTIVES or _is_number(bare):
        return 0
    if _head(bare) in _UNITS or _head(bare) in _NUMBER_WORDS:
        return 0
    if len(bare) >= _MIN_SUFFIX_TOKEN and bare.endswith(_CLAUSE_ENDINGS):
        return CLAUSE
    if bare.endswith(_FINITE_ENDINGS):
        return CLAUSE
    # A comma is a pause the writer offered, not a boundary: it is taken only when
    # nothing stronger is available before the soft maximum.
    return PAUSE if token.endswith(",") else 0


def strength(token: str, following: str) -> int:
    """Return how strong a break between these two adjacent tokens is, or zero."""
    if not _may_start(following):
        return 0
    # "இதுவும் அதுவும்" is one list, not two clauses, though both words end finite.
    if _bare(token).endswith("ும்") and _bare(following).endswith("ும்"):
        return 0
    return _may_end(token)


def boundaries(text: str) -> List[Tuple[int, int]]:
    """Return every place this text may be broken, as (offset, strength) pairs.

    The offset is where the left chunk ends; the whitespace after it belongs to
    neither side. Terminal punctuation is not scanned here - the caller already
    knows a full stop when it sees one - so every pair is a boundary Tamil marks
    with grammar rather than with a mark on the page.
    """
    tokens = [(match.group(0), match.start(), match.end()) for match in _TOKEN.finditer(text)]
    return [
        (end, found)
        for index, (token, _, end) in enumerate(tokens[:-1])
        if (found := strength(token, tokens[index + 1][0]))
    ]


def shape_pauses(text: str) -> str:
    """Return the same words with the commas a Tamil speaker says them with.

    Two rules, both of them places the grammar already pauses and the model did not
    write a mark: after a conditional clause - "கட்டலைன்னா, late fee வரும்" - and
    around a connective, in front of it mid-sentence and behind it when it opens the
    chunk. Only commas are inserted, only between whole words, and never next to a
    figure, so the sentence the customer hears is the sentence the model wrote.
    """
    tokens = [(match.group(0), match.start(), match.end()) for match in _TOKEN.finditer(text)]
    inserts = []
    for index, (token, _, end) in enumerate(tokens[:-1]):
        bare = _bare(token)
        if token[-1] in _EDGES:
            continue
        if bare in _CONNECTIVES:
            previous = tokens[index - 1][0] if index else ""
            if not previous or previous.endswith(_TERMINALS):
                inserts.append(end)
            elif previous[-1] not in _EDGES:
                inserts.append(tokens[index - 1][2])
        elif len(bare) >= _MIN_SUFFIX_TOKEN and bare.endswith(_CONDITIONAL_ENDINGS):
            inserts.append(end)
    for position in sorted(set(inserts), reverse=True):
        text = text[:position] + "," + text[position:]
    return text
