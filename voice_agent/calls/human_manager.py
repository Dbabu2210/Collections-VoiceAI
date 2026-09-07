"""Human-managed calls share lifecycle and storage, without AI dependencies."""

from voice_agent.calls.manager import CallManager
from voice_agent.config import Settings
from voice_agent.shared.models import CallSession, SessionResult
from voice_agent.shared.ports import (
    CallTransport,
    HumanCallGateway,
    OutcomeRepository,
    SessionStore,
)


class HumanCallManager(CallManager):
    """Wait for a human desk adapter to report an actual call disposition."""

    def __init__(
        self,
        sessions: SessionStore,
        outcomes: OutcomeRepository,
        gateway: HumanCallGateway,
        settings: Settings,
    ) -> None:
        """Accept stores and an explicit gateway implementation; perform no I/O."""
        super().__init__(sessions, outcomes, settings)
        self._gateway = gateway

    async def execute(self, session: CallSession, transport: CallTransport) -> SessionResult:
        """Delegate a call to the human gateway and return its reported result."""
        return await self._gateway.handle(session, transport)
