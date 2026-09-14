"""Bounded, cancellation-friendly text processing shared across providers."""

import re
from typing import AsyncIterator, List, Optional, Tuple, Union

from voice_agent.shared.tamil import CLAUSE, PAUSE, TERMINAL, boundaries, shape_pauses

_BOUNDARY = re.compile(r"[.!?।]+[\"'”’)]*(?=\s)")
_ABBREVIATIONS = frozenset({"mr", "mrs", "ms", "dr", "rs", "prof", "st", "e.g", "i.e"})


def _sentence_end(text: str, boundary: re.Match[str]) -> bool:
    """Return whether this punctuation ends a sentence rather than an abbreviation."""
    punctuation = boundary.group(0)
    if punctuation.startswith("."):
        prefix = text[: boundary.start()]
        token = prefix.rsplit(None, 1)[-1].lower() if prefix.strip() else ""
        token = token.lstrip("\"'“‘(")
        if token in _ABBREVIATIONS or (len(token) == 1 and token.isalpha()):
            return False
        if prefix.endswith(".") or punctuation.startswith(".."):
            return False
    return True


async def sse_data(lines: AsyncIterator[str], max_event_chars: int = 65536) -> AsyncIterator[str]:
    """Accept SSE lines; yield complete data events, ignoring comments/metadata.

    Raises:
        ValueError: An event exceeds the configured memory bound.
    """
    parts: List[str] = []
    size = 0
    async for line in lines:
        if not line:
            if parts:
                yield "\n".join(parts)
            parts = []
            size = 0
        elif line.startswith("data:"):
            part = line[5:].removeprefix(" ")
            size += len(part) + 1
            if size > max_event_chars:
                raise ValueError("SSE event exceeds configured limit")
            parts.append(part)
    # EOF without a blank event terminator is not a complete SSE event.


class SentenceBuffer:
    """Incremental text accumulator with a hard synthesis segment limit.

    `min_chars` makes a segment a breath rather than a sentence. Splitting at every
    full stop sounds like it should be free, and on a phone call it is not: each
    segment is its own synthesis request, its own playback, and its own drain, so a
    two-sentence reply arrives as two utterances with a round trip of dead air
    between them, and bulbul restarts its prosody at the second one. Below this many
    characters the buffer keeps accumulating and the whole short reply is spoken as
    one continuous line. Zero restores splitting at the first boundary.
    """

    def __init__(self, max_chars: int = 400, min_chars: int = 0) -> None:
        """Accept a positive segment bound and the length below which not to split."""
        if max_chars < 16:
            raise ValueError("Sentence segment bound must be at least 16")
        if not 0 <= min_chars <= max_chars:
            raise ValueError("The segment floor must be between zero and the segment bound")
        self._max_chars = max_chars
        self._min_chars = min_chars
        self._text = ""

    def push(self, delta: str) -> List[str]:
        """Accept new model text; return sentences/segments ready for synthesis."""
        self._text += delta
        ready: List[str] = []
        while self._text:
            boundary = next(
                (
                    match
                    for match in _BOUNDARY.finditer(self._text)
                    if _sentence_end(self._text, match) and match.end() >= self._min_chars
                ),
                None,
            )
            if boundary and boundary.end() <= self._max_chars:
                end = boundary.end()
            elif len(self._text) >= self._max_chars:
                end = self._text.rfind(" ", 0, self._max_chars + 1)
                if end <= 0:
                    end = self._max_chars
            else:
                break
            segment, self._text = self._text[:end].strip(), self._text[end:].lstrip()
            if segment:
                ready.append(segment)
        return ready

    def flush(self) -> str:
        """Return trailing text and reset the buffer after normal stream completion."""
        text, self._text = self._text.strip(), ""
        return text


# Time to first audio, in characters. The floor above makes a whole short reply one
# breath, which is right for every segment but the first: nothing is playing yet, so
# the caller is listening to silence while the model finishes its second sentence.
# The first segment may therefore close at the first complete clause past this, and
# every segment after it waits for the full floor.
_FIRST_SEGMENT_CHARS = 90
# How much text must sit past a boundary before it may be taken. Tamil marks a clause
# at its end, so the word after the boundary is what says whether the clause really
# ended: "கட்டி" then "இருக்கீங்க" is one verb, and cutting between them on the
# evidence available before the second word arrives is exactly the mistake to avoid.
_LOOKAHEAD_CHARS = 24
# How much of the next sentence must have arrived before a full stop may end a
# segment. A reply that closes on a short question - "எது உங்களுக்கு வசதியா
# இருக்கும்?" - otherwise sends that question alone, as its own synthesis request after
# a drain, and a live call's questions were heard as statements that way. Held back,
# the question reaches `flush` with the sentence in front of it and is spoken in the
# same breath. A longer next sentence still lets the first segment close early; the
# first-segment test clears this by nine characters.
_SHORT_TAIL_CHARS = 60
# What taking a weaker boundary is worth in characters of distance from the soft
# maximum. A clause end 40 characters early beats a comma at the maximum; a comma
# still beats running on to the hard bound and cutting between two words.
_PENALTIES = {TERMINAL: 0, CLAUSE: 40, PAUSE: 150}


class TamilSentenceBuffer:
    """The same accumulator, cut where Tamil grammar allows rather than at a mark.

    A segment is one synthesis request, one playback and one drain, so the silence
    between two segments is not free and cannot be removed - it can only be put
    somewhere a speaker would have paused anyway. That is the whole design: fewer
    boundaries than punctuation offers, each one at a place `shared/tamil.py` says a
    Tamil clause actually ends, and the text either side of it shaped so bulbul
    pauses there too.

    `soft_max_chars` is where a segment wants to end, not where it is cut. Past it the
    buffer takes the safe boundary nearest that length - a clause end 60 characters
    early rather than a comma right on it - and only a buffer with no safe boundary
    at all runs on to `max_chars`, where it falls back to a word break to stay within
    what the socket accepts.
    """

    def __init__(self, max_chars: int = 500, min_chars: int = 0, soft_max_chars: int = 320) -> None:
        """Accept the hard bound, the segment floor, and the length to aim for."""
        if max_chars < 16:
            raise ValueError("Sentence segment bound must be at least 16")
        if not 0 <= min_chars <= max_chars:
            raise ValueError("The segment floor must be between zero and the segment bound")
        self._max_chars = max_chars
        self._min_chars = min_chars
        # A floor above the target simply moves the target: the caller asked for
        # segments that long, and cutting below the floor is what it forbids.
        self._soft_max_chars = max(min(soft_max_chars, max_chars), min_chars)
        self._text = ""
        self._spoken = False

    def push(self, delta: str) -> List[str]:
        """Accept new model text; return segments ready for synthesis."""
        self._text += delta
        ready: List[str] = []
        while (end := self._cut()) is not None and end > 0:
            segment, self._text = self._text[:end].strip(), self._text[end:].lstrip()
            if not segment:
                break
            ready.append(shape_pauses(segment))
            self._spoken = True
        return ready

    def _candidates(self, text: str) -> List[Tuple[int, int]]:
        """Return every offset this buffer may be cut at, weakest evidence included."""
        terminal = [
            (match.end(), TERMINAL)
            for match in _BOUNDARY.finditer(text)
            if _sentence_end(text, match)
        ]
        return sorted(terminal + boundaries(text))

    def _cut(self) -> Optional[int]:
        """Return where to cut the buffer now, or None to keep accumulating."""
        text = self._text
        floor = self._min_chars if self._spoken else min(self._min_chars, _FIRST_SEGMENT_CHARS)
        candidates = [
            (offset, found)
            for offset, found in self._candidates(text)
            if floor <= offset <= self._max_chars
        ]
        finished = next(
            (
                offset
                for offset, found in candidates
                if found == TERMINAL and offset + _SHORT_TAIL_CHARS <= len(text)
            ),
            None,
        )
        if finished is not None:
            return finished
        if len(text) < self._soft_max_chars:
            return None
        # Everything else is a boundary the grammar implies rather than states, so it
        # is only trusted once the words after it have arrived to confirm it.
        confirmed = [pair for pair in candidates if pair[0] + _LOOKAHEAD_CHARS <= len(text)]
        if confirmed:
            return min(confirmed, key=self._distance)[0]
        if len(text) < self._max_chars:
            return None
        end = text.rfind(" ", 0, self._max_chars + 1)
        return end if end > 0 else self._max_chars

    def _distance(self, candidate: Tuple[int, int]) -> int:
        """Return how far a boundary is from where this segment wanted to end."""
        offset, found = candidate
        return abs(offset - self._soft_max_chars) + _PENALTIES[found]

    def flush(self) -> str:
        """Return trailing text and reset the buffer after normal stream completion."""
        text, self._text = self._text.strip(), ""
        self._spoken = True
        return shape_pauses(text)


def segmenter(language: str, min_chars: int = 0) -> Union[SentenceBuffer, TamilSentenceBuffer]:
    """Return the segmenter for the language this reply will be spoken in."""
    if language == "ta-IN":
        return TamilSentenceBuffer(min_chars=min_chars)
    return SentenceBuffer(min_chars=min_chars)
