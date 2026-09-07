"""In-memory adapters for deterministic tests and explicitly ephemeral demos."""

from time import monotonic
from typing import Dict, Optional, Tuple

from voice_agent.shared.errors import OutcomeConflict
from voice_agent.shared.models import CallOutcome, CallSession


class MemorySessionStore:
    """Single-process TTL snapshots; not a substitute for shared Redis."""

    def __init__(self) -> None:
        """Create an empty store with no external resources."""
        self._values: Dict[str, Tuple[float, str]] = {}

    async def put(self, call_id: str, payload: str, ttl_seconds: int) -> None:
        """Store a snapshot until its monotonic expiry deadline."""
        self._values[call_id] = (monotonic() + ttl_seconds, payload)

    async def get(self, call_id: str) -> Optional[str]:
        """Return a live snapshot or None, removing expired values on access."""
        value = self._values.get(call_id)
        if value is None:
            return None
        if value[0] <= monotonic():
            self._values.pop(call_id, None)
            return None
        return value[1]

    async def delete(self, call_id: str) -> None:
        """Remove a snapshot if present."""
        self._values.pop(call_id, None)


class MemoryOutcomeRepository:
    """Match durable admission/idempotency semantics within one process."""

    def __init__(self) -> None:
        """Initialize separate admission and terminal record collections."""
        self._sessions: Dict[str, CallSession] = {}
        self.outcomes: Dict[str, CallOutcome] = {}

    async def begin(self, session: CallSession) -> bool:
        """Reserve an attempt ID atomically on the owning event loop."""
        call_id = session.request.call_id
        if call_id in self._sessions:
            return False
        self._sessions[call_id] = session
        return True

    async def finish(self, outcome: CallOutcome) -> None:
        """Store the first terminal outcome; identical retries are harmless."""
        session = self._sessions.get(outcome.call_id)
        previous = self.outcomes.get(outcome.call_id)
        if session is None or session.request.account_id != outcome.account_id:
            raise OutcomeConflict("Outcome does not match an admitted call")
        if previous is not None and previous != outcome:
            raise OutcomeConflict("Call already has a different terminal outcome")
        self.outcomes[outcome.call_id] = outcome

    async def get(self, call_id: str) -> Optional[CallOutcome]:
        """Return the committed terminal record if present."""
        return self.outcomes.get(call_id)
