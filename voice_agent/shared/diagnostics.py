"""Payload-free timing for asynchronous operations without changing cancellation."""

import asyncio
import logging
from time import monotonic
from types import TracebackType
from typing import Optional, Type

_LOG = logging.getLogger(__name__)


class OperationLog:
    """Log operation boundaries; never suppress errors or record customer content."""

    def __init__(self, call_id: str, stage: str) -> None:
        """Accept an opaque call ID and a static stage label; perform no I/O."""
        self._call_id = call_id
        self._stage = stage
        self._started = 0.0

    def __enter__(self) -> "OperationLog":
        """Start the monotonic timer and return this operation's log context."""
        self._started = monotonic()
        _LOG.info("Call %s: %s started", self._call_id, self._stage)
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        """Report completion, cancellation, or exception type; propagate every exception."""
        elapsed = monotonic() - self._started
        if exc_type is None:
            result = "completed"
        elif issubclass(exc_type, asyncio.CancelledError):
            result = "cancelled"
        else:
            result = "failed (" + exc_type.__name__ + ")"
        _LOG.info("Call %s: %s %s after %.2fs", self._call_id, self._stage, result, elapsed)
