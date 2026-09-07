"""Bounded, cancellation-friendly text processing shared across providers."""

import re
from typing import AsyncIterator, List

_BOUNDARY = re.compile(r"[.!?।]+[\"'”’)]*(?=\s)")
_ABBREVIATIONS = frozenset({"mr", "mrs", "ms", "dr", "rs", "prof", "st", "e.g", "i.e"})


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
    """Incremental text accumulator with a hard synthesis segment limit."""

    def __init__(self, max_chars: int = 400) -> None:
        """Accept a positive segment bound; initialize an empty buffer."""
        if max_chars < 16:
            raise ValueError("Sentence segment bound must be at least 16")
        self._max_chars = max_chars
        self._text = ""

    def push(self, delta: str) -> List[str]:
        """Accept new model text; return sentences/segments ready for synthesis."""
        self._text += delta
        ready: List[str] = []
        while self._text:
            boundary = next(
                (match for match in _BOUNDARY.finditer(self._text) if self._is_sentence_end(match)),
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

    def _is_sentence_end(self, boundary: re.Match[str]) -> bool:
        punctuation = boundary.group(0)
        if punctuation.startswith("."):
            prefix = self._text[: boundary.start()]
            token = prefix.rsplit(None, 1)[-1].lower() if prefix.strip() else ""
            token = token.lstrip("\"'“‘(")
            if token in _ABBREVIATIONS or (len(token) == 1 and token.isalpha()):
                return False
            if prefix.endswith(".") or punctuation.startswith(".."):
                return False
        return True

    def flush(self) -> str:
        """Return trailing text and reset the buffer after normal stream completion."""
        text, self._text = self._text.strip(), ""
        return text
