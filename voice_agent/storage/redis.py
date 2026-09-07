"""Redis is a shared temporary store; call admission remains in PostgreSQL."""

from typing import Optional

from redis.asyncio import Redis


class RedisSessionStore:
    """Namespace snapshots and expire them automatically."""

    def __init__(self, client: Redis, prefix: str = "voice:sessions:") -> None:
        """Accept a worker-owned Redis client configured with decode_responses=True."""
        self._client = client
        self._prefix = prefix

    async def put(self, call_id: str, payload: str, ttl_seconds: int) -> None:
        """Write a JSON snapshot atomically with a positive TTL."""
        if ttl_seconds <= 0:
            raise ValueError("Session TTL must be positive")
        await self._client.set(self._prefix + call_id, payload, ex=ttl_seconds)

    async def get(self, call_id: str) -> Optional[str]:
        """Return a snapshot for inspection/recovery, or None if it has expired."""
        value = await self._client.get(self._prefix + call_id)
        return str(value) if value is not None else None

    async def delete(self, call_id: str) -> None:
        """Delete a committed call's temporary snapshot."""
        await self._client.delete(self._prefix + call_id)
