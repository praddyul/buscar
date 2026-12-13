"""Provider interface. Every job source implements this."""
from __future__ import annotations

from abc import ABC, abstractmethod

from jobpilot.models import Job, SearchQuery


class ProviderError(Exception):
    """Raised when a provider fails (bad key, quota exceeded, network down...)."""


class JobProvider(ABC):
    name: str = "base"

    @abstractmethod
    def is_configured(self) -> bool:
        """True if the API keys for this provider are present."""

    @abstractmethod
    def search(self, query: SearchQuery) -> list[Job]:
        """Call the API and return normalized Job objects. Raise ProviderError on failure."""
