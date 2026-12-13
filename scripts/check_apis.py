"""Live health check for Gemini, JSearch, and Adzuna. Prints status only, never the keys."""
from jobpilot import config
from jobpilot.llm import LLMError, generate_with_fallback
from jobpilot.models import SearchQuery
from jobpilot.providers import AdzunaProvider, JSearchProvider, ProviderError


def main() -> None:
    print("=== Configured keys ===")
    for name, ok in config.check_keys().items():
        print(f"  {'OK     ' if ok else 'MISSING'}  {name}")

    print("\n=== Live API checks ===")
    try:
        resp, model = generate_with_fallback("Reply with just: ready")
        print(f"  GEMINI   OK  (via {model}): {(resp.text or '').strip()[:30]}")
    except LLMError as e:
        print(f"  GEMINI   FAIL  {e}")

    q = SearchQuery("python developer", location="Hyderabad", date_posted="week", num_results=5)
    for provider in (JSearchProvider(), AdzunaProvider()):
        try:
            jobs = provider.search(q)
            print(f"  {provider.name.upper():<8} OK  ({len(jobs)} jobs)")
        except ProviderError as e:
            print(f"  {provider.name.upper():<8} FAIL  {e}")


if __name__ == "__main__":
    main()
