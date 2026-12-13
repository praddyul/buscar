from jobpilot.providers.adzuna import AdzunaProvider
from jobpilot.providers.base import JobProvider, ProviderError
from jobpilot.providers.jsearch import JSearchProvider


def all_providers() -> list[JobProvider]:
    return [JSearchProvider(), AdzunaProvider()]


__all__ = ["JobProvider", "ProviderError", "JSearchProvider", "AdzunaProvider", "all_providers"]
