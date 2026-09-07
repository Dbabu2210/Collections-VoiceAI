"""Local evidence adapters; no implicit payment API requests."""

import json
from pathlib import Path
from typing import Dict, Protocol, Tuple

from pydantic import TypeAdapter

from voice_agent.personas.models import AccountEvidence


class EvidenceStore(Protocol):
    """Read verified account facts from an explicit business data source."""

    async def get(self, account_id: str) -> AccountEvidence:
        """Return available evidence; missing data must remain explicitly unknown."""
        ...


class LocalEvidenceStore:
    """Validated local snapshots for a demo; never implies a live bank lookup."""

    def __init__(self, records: Dict[str, AccountEvidence]) -> None:
        """Accept validated records indexed by their matching account IDs."""
        if any(key != record.account_id for key, record in records.items()):
            raise ValueError("Evidence key does not match its account ID")
        self._records = dict(records)

    @classmethod
    def from_file(cls, path: Path) -> "LocalEvidenceStore":
        """Read a JSON object of account records; validate it without any network I/O."""
        records = TypeAdapter(Dict[str, AccountEvidence]).validate_python(
            json.loads(path.read_text(encoding="utf-8"))
        )
        return cls(records)

    async def get(self, account_id: str) -> AccountEvidence:
        """Return a local snapshot, or explicit unknown evidence for a missing account."""
        return self._records.get(account_id, AccountEvidence(account_id=account_id))

    def records(self) -> Tuple[AccountEvidence, ...]:
        """Return the local records for a masked operator selection menu."""
        return tuple(self._records.values())
