"""AI call manager using one shared orchestrator per worker."""

from voice_agent.calls.manager import CallManager
from voice_agent.config import Settings
from voice_agent.orchestration.orchestrator import Orchestrator
from voice_agent.shared.models import CallSession, SessionResult
from voice_agent.shared.ports import CallTransport, OutcomeRepository, SessionStore


class AgentManager(CallManager):
    """Manage automated call lifecycles and persist orchestrator results."""

    def __init__(
        self,
        sessions: SessionStore,
        outcomes: OutcomeRepository,
        orchestrator: Orchestrator,
        settings: Settings,
    ) -> None:
        """Accept stores and a worker-shared orchestrator; allocate no call state."""
        super().__init__(sessions, outcomes, settings)
        self._orchestrator = orchestrator

    async def execute(self, session: CallSession, transport: CallTransport) -> SessionResult:
        """Dispatch a call to the orchestrator and return its terminal result."""
        return await self._orchestrator.run(session, transport)
