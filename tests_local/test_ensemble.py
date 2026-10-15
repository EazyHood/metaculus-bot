"""Offline checks for the free-model ensemble in main.py (no network, no keys).

Run from the repo root:  python tests_local/test_ensemble.py
"""

import asyncio
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

for key in ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "TAVILY_API_KEY"):
    os.environ.pop(key, None)

import main  # noqa: E402


class FakeLlm:
    def __init__(self, model: str, fail: bool = False) -> None:
        self.model = model
        self.fail = fail
        self.calls = 0

    async def invoke(self, prompt: str) -> str:
        self.calls += 1
        await asyncio.sleep(0.01)
        if self.fail:
            raise RuntimeError(f"{self.model} is overloaded")
        return f"reasoning from {self.model}\nProbability: 40%"


def check(condition: bool, message: str) -> None:
    print(("PASS " if condition else "FAIL ") + message)
    if not condition:
        raise SystemExit(1)


def test_members_follow_keys() -> None:
    check(main.build_ensemble() == [], "no keys -> no members")
    os.environ["OPENROUTER_API_KEY"] = "x"
    check(len(main.build_ensemble()) == 1, "only OpenRouter -> 1 member")
    check(main.build_parser_llm().model.startswith("openrouter/"), "parser falls back to OpenRouter")
    os.environ["GEMINI_API_KEY"] = "x"
    os.environ["GROQ_API_KEY"] = "x"
    members = main.build_ensemble()
    check([m[0].model for m in members] == [
        "gemini/gemini-3.8-flash", "groq/openai/gpt-oss-120b",
        "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free"], "three keys -> Gemini, Groq, OpenRouter")
    check(members[1][-1].model == "gemini/gemini-3.5-flash-lite", "Groq member falls back to Gemini Flash-Lite")
    check(main.build_parser_llm().model == "gemini/gemini-3.5-flash-lite", "parser moves to Gemini Flash-Lite")
    for key in ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"):
        os.environ.pop(key)


def make_bot(ensemble: list) -> main.FallTemplateBot2026:
    bot = main.FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=3,
        enable_summarize_research=False,
        llms={"default": "openrouter/x", "summarizer": "openrouter/x",
              "researcher": "no_research", "parser": "openrouter/x"},
    )
    bot._ensemble = ensemble
    bot._member_calls = {}
    bot._throttles = {}
    return bot


async def test_rotation_and_fallback() -> None:
    a, b_down, b_up, c = FakeLlm("gemini/a"), FakeLlm("groq/b", fail=True), FakeLlm("gemini/b2"), FakeLlm("openrouter/c")
    bot = make_bot([[a], [b_down, b_up], [c]])
    question = SimpleNamespace(page_url="https://example/q1")
    texts = await asyncio.gather(*(bot._invoke_member(question, "p") for _ in range(3)))
    used = sorted(t.rsplit("(Model: ", 1)[1].rstrip(")") for t in texts)
    check(used == ["gemini/a", "gemini/b2", "openrouter/c"], f"3 predictions use 3 members, with fallback: {used}")
    check(b_down.calls == 1 and b_up.calls == 1, "failed model tried once, then its fallback")
    other = SimpleNamespace(page_url="https://example/q2")
    first = await bot._invoke_member(other, "p")
    check(first.endswith("(Model: gemini/a)"), "a new question starts again at member 0")


async def test_all_fail_raises() -> None:
    bot = make_bot([[FakeLlm("groq/x", fail=True), FakeLlm("gemini/y", fail=True)]])
    try:
        await bot._invoke_member(SimpleNamespace(page_url="u"), "p")
    except RuntimeError as error:
        check("Every model in this ensemble member failed" in str(error), "a dead member raises with both errors")
        return
    check(False, "a dead member should raise")


async def test_throttle_spacing() -> None:
    main._MIN_SECONDS_BETWEEN_CALLS["groq"] = 0.3
    llm = FakeLlm("groq/z")
    bot = make_bot([[llm]])
    start = time.perf_counter()
    await asyncio.gather(*(bot._invoke_member(SimpleNamespace(page_url=f"u{i}"), "p") for i in range(3)))
    elapsed = time.perf_counter() - start
    check(elapsed >= 0.6, f"3 calls to one provider are spaced (took {elapsed:.2f} s, needs >= 0.6)")


async def test_research_survives_failures() -> None:
    os.environ["TAVILY_API_KEY"] = "x"
    os.environ["GEMINI_API_KEY"] = "x"
    bot = make_bot([])

    async def broken(question):
        raise RuntimeError("network down")

    bot._tavily_news = broken
    bot._google_grounded_research = broken
    main.FallTemplateBot2026._grounding_ok = True
    research = await bot.run_research(SimpleNamespace(page_url="u", question_text="q"))
    check(research == "", "research returns empty text when both sources fail")
    check(main.FallTemplateBot2026._grounding_ok is False, "grounding switches itself off after a failure")

    async def tavily_ok(question):
        return "## Recent news (Tavily)\n- item"

    bot._tavily_news = tavily_ok
    research = await bot.run_research(SimpleNamespace(page_url="u", question_text="q"))
    check(research.startswith("## Recent news"), "Tavily text reaches the forecast prompt")
    os.environ.pop("TAVILY_API_KEY")
    os.environ.pop("GEMINI_API_KEY")


if __name__ == "__main__":
    test_members_follow_keys()
    asyncio.run(test_rotation_and_fallback())
    asyncio.run(test_all_fail_raises())
    asyncio.run(test_throttle_spacing())
    asyncio.run(test_research_survives_failures())
    print("ALL PASSED")
