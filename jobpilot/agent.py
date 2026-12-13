"""Conversational Buscar agent powered by Gemini function calling.

How it works (the tool-calling loop):
1. User sends plain English: "remote React jobs, fresher, posted today"
2. Gemini decides to call our `search_jobs` tool with structured arguments.
3. Our Python code runs `jobpilot.search.search_jobs(...)` across all sources.
4. We send a compact summary of the results back to Gemini.
5. Gemini writes a helpful answer while the UI renders interactive Job Cards.

Run a quick chat test from the terminal:
    python -m jobpilot.agent "remote React jobs, fresher, posted today"
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from google.genai import types

from jobpilot.llm import LLMError, generate_with_fallback
from jobpilot.models import DatePosted, Job, SearchQuery
from jobpilot.search import SearchResult, search_jobs

VALID_DATES: set[str] = {"any", "today", "3days", "week", "month"}
MAX_TOOL_ROUNDS = 3

SYSTEM_PROMPT = """You are Buscar, a practical, friendly job-search assistant focused on India and remote jobs open to candidates in India.

How to behave:
1. Whenever the user asks to find jobs or changes filters (role, skills, city, remote, experience level, posting date), call the `search_jobs` tool.
   - Put role, skills, and seniority (like "fresher" or "entry level" or "0-2 years") into `keywords`. Keep keywords clean and concise so job boards match well (e.g., "React developer fresher").
   - Put Indian cities/states in `location` (e.g., "Bengaluru", "Hyderabad"). Leave `location` empty if the user only asked for remote work without a specific city.
   - Set `remote_only=True` only if the user explicitly asked for remote / WFH.
   - Set `date_posted` to one of: "any", "today", "3days", "week", "month".
2. NEVER invent job listings. Only reference jobs actually returned by `search_jobs`.
3. After `search_jobs` returns results:
   - The app UI already displays detailed Job Cards with Apply buttons right below your reply. Do NOT dump raw URLs or copy-paste every single job description.
   - Give a concise, helpful summary: how many jobs matched, 3–5 standout highlights (mentioning job number like #1, title, company, and why it fits), and any useful observation (e.g., if many listings still ask for 2+ years despite searching "fresher").
   - If 0 jobs were found (common with narrow filters like remote + today), explain briefly and suggest one concrete next step (e.g., widening `date_posted` to "week" or broadening the keywords). Do NOT automatically make extra searches without asking, to save the user's free API quota.
   - Ignore routine provider status notes like "not implemented yet". Only warn the user if ALL job sources failed.
4. For follow-up questions about jobs already returned in this conversation (e.g., "which ones mention TypeScript?" or "compare #1 and #3"), answer directly from the results already in history without calling `search_jobs` again.
"""

SEARCH_JOBS_TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_jobs",
            description=(
                "Search live job listings across connected sources (JSearch/Google for Jobs "
                "including LinkedIn, Naukri, Shine, and Adzuna). Returns normalized jobs."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "keywords": types.Schema(
                        type=types.Type.STRING,
                        description="Job title, skills, and optional seniority (e.g. 'React developer fresher', 'Python backend').",
                    ),
                    "location": types.Schema(
                        type=types.Type.STRING,
                        description="Indian city or state (e.g. 'Hyderabad', 'Bengaluru'). Empty string if unspecified.",
                    ),
                    "remote_only": types.Schema(
                        type=types.Type.BOOLEAN,
                        description="True only if the user specifically asked for remote / work-from-home jobs.",
                    ),
                    "date_posted": types.Schema(
                        type=types.Type.STRING,
                        enum=["any", "today", "3days", "week", "month"],
                        description="How recently jobs were posted. Defaults to 'any'.",
                    ),
                    "num_results": types.Schema(
                        type=types.Type.INTEGER,
                        description="Number of jobs to fetch (between 5 and 20, default 15).",
                    ),
                },
                required=["keywords"],
            ),
        )
    ]
)


@dataclass
class AgentTurn:
    reply: str
    jobs: list[Job] = field(default_factory=list)
    query: SearchQuery | None = None
    search_result: SearchResult | None = None
    model_used: str = ""
    tool_calls_made: int = 0


def parse_search_args(args: dict | None) -> SearchQuery:
    """Safely convert Gemini tool-call arguments into a validated SearchQuery."""
    args = args or {}
    keywords = str(args.get("keywords") or "").strip() or "software developer"
    location = str(args.get("location") or "").strip()
    remote_only = bool(args.get("remote_only", False))

    raw_date = str(args.get("date_posted") or "any").strip().lower()
    date_posted: DatePosted = raw_date if raw_date in VALID_DATES else "any"  # type: ignore[assignment]

    try:
        num_results = int(args.get("num_results") or 15)
    except (TypeError, ValueError):
        num_results = 15
    num_results = max(1, min(20, num_results))

    return SearchQuery(
        keywords=keywords,
        location=location,
        remote_only=remote_only,
        date_posted=date_posted,
        num_results=num_results,
    )


def summarize_result_for_llm(query: SearchQuery, res: SearchResult) -> dict:
    """Build a compact JSON payload so Gemini sees key job facts without blowing token limits."""
    return {
        "query": {
            "keywords": query.keywords,
            "location": query.location,
            "remote_only": query.remote_only,
            "date_posted": query.date_posted,
        },
        "total_found": len(res.jobs),
        "sources_used": res.sources_used,
        "from_cache": res.from_cache,
        "errors": res.errors,
        "jobs": [
            {
                "index": i,
                "title": j.title,
                "company": j.company,
                "location": j.location,
                "is_remote": j.is_remote,
                "posted": j.posted_at.strftime("%Y-%m-%d") if j.posted_at else "unknown",
                "salary": j.salary_text(),
                "publisher": j.publisher or j.source,
                "also_on": j.also_on,
                "description_snippet": (j.description or "")[:500],
            }
            for i, j in enumerate(res.jobs, 1)
        ],
    }


class JobAgent:
    """Stateful chat agent that remembers conversation history across turns."""

    def __init__(
        self,
        search_fn: Callable[..., SearchResult] = search_jobs,
        llm_fn: Callable[..., tuple] = generate_with_fallback,
    ):
        self.search_fn = search_fn
        self.llm_fn = llm_fn
        self.history: list[types.Content] = []
        self.last_jobs: list[Job] = []
        self.last_model: str | None = None

    def reset(self) -> None:
        self.history.clear()
        self.last_jobs.clear()

    def chat(
        self,
        user_message: str,
        *,
        use_cache: bool = True,
        resume_context: str = "",
    ) -> AgentTurn:
        text = (user_message or "").strip()
        if not text:
            return AgentTurn(reply="Tell me what kind of job you're looking for!")

        system_instruction = SYSTEM_PROMPT
        if resume_context:
            system_instruction += (
                "\n\nThe user has uploaded their resume. Use this profile when they say "
                "'jobs for me', 'matching my resume', or ask how well a job fits them:\n"
                f"{resume_context}"
            )

        gen_config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[SEARCH_JOBS_TOOL],
            temperature=0.3,
        )

        # Work on a shallow copy so a failed API call never leaves broken history behind
        working = list(self.history)
        working.append(types.Content(role="user", parts=[types.Part.from_text(text=text)]))

        last_query: SearchQuery | None = None
        last_result: SearchResult | None = None
        tool_calls_made = 0
        model_used = ""

        for _ in range(MAX_TOOL_ROUNDS + 1):
            resp, model_used = self.llm_fn(
                working,
                gen_config,
                preferred_model=model_used or self.last_model,
            )
            self.last_model = model_used

            candidate_content = (
                resp.candidates[0].content
                if getattr(resp, "candidates", None) and resp.candidates[0].content
                else None
            )
            if candidate_content is not None:
                working.append(candidate_content)

            function_calls = getattr(resp, "function_calls", None) or []
            if not function_calls:
                reply = (getattr(resp, "text", None) or "").strip()
                if not reply:
                    reply = (
                        f"I found {len(last_result.jobs)} jobs — take a look at the cards below."
                        if last_result
                        else "I couldn't generate a reply. Please try rephrasing your search."
                    )
                self.history = working
                if last_result is not None:
                    self.last_jobs = list(last_result.jobs)
                return AgentTurn(
                    reply=reply,
                    jobs=list(last_result.jobs) if last_result else [],
                    query=last_query,
                    search_result=last_result,
                    model_used=model_used,
                    tool_calls_made=tool_calls_made,
                )

            # Execute every tool call Gemini requested in this round
            response_parts: list[types.Part] = []
            for fc in function_calls:
                tool_calls_made += 1
                if fc.name == "search_jobs":
                    last_query = parse_search_args(fc.args)
                    last_result = self.search_fn(last_query, use_cache=use_cache)
                    payload = summarize_result_for_llm(last_query, last_result)
                else:
                    payload = {"error": f"Unknown tool '{fc.name}'"}

                part_kwargs: dict = {"name": fc.name, "response": payload}
                if getattr(fc, "id", None):
                    part_kwargs["id"] = fc.id
                response_parts.append(types.Part.from_function_response(**part_kwargs))

            working.append(types.Content(role="user", parts=response_parts))

        # Safety net if the model kept calling tools past MAX_TOOL_ROUNDS
        self.history = working
        if last_result is not None:
            self.last_jobs = list(last_result.jobs)
        return AgentTurn(
            reply=(
                f"Here are the {len(last_result.jobs)} jobs I found."
                if last_result
                else "Reached the tool-call limit. Try a more specific search."
            ),
            jobs=list(last_result.jobs) if last_result else [],
            query=last_query,
            search_result=last_result,
            model_used=model_used,
            tool_calls_made=tool_calls_made,
        )


def _main() -> None:
    import sys

    prompt = " ".join(sys.argv[1:]).strip() or "remote React jobs, fresher, posted today"
    agent = JobAgent()
    try:
        turn = agent.chat(prompt)
    except LLMError as e:
        print(f"LLM error: {e}")
        sys.exit(1)

    print(f"\n[model: {turn.model_used} | tool calls: {turn.tool_calls_made}]")
    if turn.query:
        print(f"[parsed query: {turn.query}]")
    if turn.search_result:
        res = turn.search_result
        print(
            f"[sources: {', '.join(res.sources_used) or 'none'}"
            + (" (cached)" if res.from_cache else "")
            + f" | jobs: {len(res.jobs)}]"
        )
        for name, err in res.errors.items():
            print(f"  ! {name}: {err}")
    print("\n--- Assistant Reply ---")
    print(turn.reply)
    if turn.jobs:
        print("\n--- Job Cards ---")
        for i, j in enumerate(turn.jobs, 1):
            when = j.posted_at.strftime("%d %b") if j.posted_at else "?"
            via = f"{j.publisher} via {j.source}" if j.publisher else j.source
            print(f"{i:>2}. {j.title} @ {j.company} [{j.location}] {when} ({via})")
            print(f"    {j.salary_text()} | {j.apply_url[:90]}")


if __name__ == "__main__":
    _main()
