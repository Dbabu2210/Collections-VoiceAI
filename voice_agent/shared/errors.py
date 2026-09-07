"""Stable application errors for adapters and call admission."""


class ProviderError(RuntimeError):
    """A provider request failed; messages must omit credentials and call text."""


class CapacityExceeded(RuntimeError):
    """Worker has no admission slots; router should select another worker."""


class DuplicateCall(RuntimeError):
    """This attempt ID is already admitted or has a durable outcome."""


class OutcomeConflict(RuntimeError):
    """An attempt was finalized with a different outcome, or never admitted."""
