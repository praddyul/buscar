"""Tests for LLM fallback and the Gemini JobAgent tool-calling loop (no real API calls)."""
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.genai import errors, types

from jobpilot.agent import JobAgent, parse_search_args
from jobpilot.llm import LLMError, build_model_chain, generate_with_fallback, reset_cooldowns
from jobpilot.models import Job, SearchQuery
from jobpilot.search import SearchResult


def _sample_job(title="React Developer (Fresher)", company="Acme India"):
    return Job(
        id="jsearch:1",
        title=title,
        company=company,
        location="Bengaluru, Karnataka",
        apply_url="https://example.com/apply/1",
        source="jsearch",
        publisher="LinkedIn",
        description="Build React UIs with TypeScript and REST APIs. 0-1 years experience.",
        posted_at=datetime(2026, 12, 10, tzinfo=timezone.utc),
        is_remote=True,
    )


def _fake_response(text="", function_calls=None):
    parts = []
    if text:
        parts.append(types.Part.from_text(text=text))
    for fc in function_calls or []:
        parts.append(types.Part(function_call=types.FunctionCall(name=fc.name, args=fc.args)))
    content = types.Content(role="model", parts=parts)
    return SimpleNamespace(
        text=text,
        function_calls=function_calls or [],
        candidates=[SimpleNamespace(content=content)],
    )


def test_parse_search_args_validates_and_clamps():
    q = parse_search_args(
        {
            "keywords": "React fresher",
            "location": "Hyderabad",
            "remote_only": True,
            "date_posted": "today",
            "num_results": 999,
        }
    )
    assert q == SearchQuery("React fresher", "Hyderabad", True, "today", 20)

    q_bad = parse_search_args({"keywords": "", "date_posted": "yesterday", "num_results": -5})
    assert q_bad.keywords == "software developer"
    assert q_bad.date_posted == "any"
    assert q_bad.num_results == 1


def test_build_model_chain_prefers_requested_and_dedupes():
    chain = build_model_chain(preferred="gemini-3.5-flash-lite")
    assert chain[0] == "gemini-3.5-flash-lite"
    assert len(chain) == len(set(chain))


def test_generate_with_fallback_recovers_from_503():
    reset_cooldowns()
    client = MagicMock()
    err_503 = errors.APIError(503, {"error": {"message": "overloaded"}})
    ok_resp = _fake_response(text="ready")
    client.models.generate_content.side_effect = [err_503, ok_resp]

    resp, model = generate_with_fallback(
        "hi",
        models=["gemini-3.8-flash", "gemini-3.5-flash-lite"],
        client=client,
    )
    assert resp is ok_resp
    assert model == "gemini-3.5-flash-lite"
    assert client.models.generate_content.call_count == 2
    # Busy model should now be demoted to the back of the chain during cooldown
    chain = build_model_chain(preferred="gemini-3.8-flash")
    assert chain[-1] == "gemini-3.8-flash"
    reset_cooldowns()


def test_generate_with_fallback_stops_immediately_on_401():
    client = MagicMock()
    client.models.generate_content.side_effect = errors.APIError(401, {"error": {"message": "bad key"}})

    with pytest.raises(LLMError, match="401"):
        generate_with_fallback("hi", models=["m1", "m2"], client=client)
    assert client.models.generate_content.call_count == 1


def test_agent_calls_search_tool_and_summarizes():
    fc = SimpleNamespace(
        id="call-1",
        name="search_jobs",
        args={"keywords": "React fresher", "remote_only": True, "date_posted": "today"},
    )
    llm_replies = iter(
        [
            (_fake_response(function_calls=[fc]), "gemini-3.5-flash-lite"),
            (_fake_response(text="Found 1 remote React job posted today (#1 at Acme India)."), "gemini-3.5-flash-lite"),
        ]
    )
    seen_queries = []

    def fake_search(query: SearchQuery, use_cache: bool = True) -> SearchResult:
        seen_queries.append((query, use_cache))
        return SearchResult(jobs=[_sample_job()], sources_used=["jsearch"])

    agent = JobAgent(search_fn=fake_search, llm_fn=lambda *a, **kw: next(llm_replies))
    turn = agent.chat("remote React jobs, fresher, posted today")

    assert turn.tool_calls_made == 1
    assert turn.query.keywords == "React fresher"
    assert turn.query.remote_only is True
    assert turn.query.date_posted == "today"
    assert len(turn.jobs) == 1
    assert "Acme India" in turn.reply
    assert seen_queries[0][1] is True


def test_agent_answers_followup_without_extra_search():
    search_calls = 0

    def fake_search(query, use_cache=True):
        nonlocal search_calls
        search_calls += 1
        return SearchResult(jobs=[_sample_job()], sources_used=["jsearch"])

    llm_replies = iter(
        [
            (_fake_response(text="Job #1 mentions TypeScript in its description."), "gemini-3.5-flash-lite"),
        ]
    )
    agent = JobAgent(search_fn=fake_search, llm_fn=lambda *a, **kw: next(llm_replies))
    turn = agent.chat("which one mentions TypeScript?")

    assert search_calls == 0
    assert turn.tool_calls_made == 0
    assert turn.jobs == []
    assert "TypeScript" in turn.reply


def test_agent_does_not_corrupt_history_when_llm_fails():
    def failing_llm(*a, **kw):
        raise LLMError("outage")

    agent = JobAgent(llm_fn=failing_llm)
    with pytest.raises(LLMError):
        agent.chat("python jobs")
    assert agent.history == []
