"""Offline checks for the model roster, the fallback chain and the research helpers
in main.py (no network, no keys).

Run from the repo root:  python tests_local/test_ensemble.py
"""

import asyncio
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

KEYS = (
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "OPENROUTER_API_KEY",
    "TAVILY_API_KEY",
    "FORECAST_MODELS",
    "ALLOW_WEAK_FORECASTERS",
)
for key in KEYS:
    os.environ.pop(key, None)
# litellm would otherwise download its price list when it is imported.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

import main  # noqa: E402

HYDROGEN = "gemini/gemini-4-hydrogen"
FLASH = "gemini/gemini-3.8-flash"
OLD_FLASH = "gemini/gemini-3.6-flash"


class FakeLlm:
    def __init__(self, model: str, fail: str = "") -> None:
        self.model = model
        self.fail = fail
        self.calls = 0

    async def invoke(self, prompt: str, system_prompt: str | None = None) -> str:
        self.calls += 1
        await asyncio.sleep(0.01)
        if self.fail == "rate":
            raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")
        if self.fail:
            raise RuntimeError(f"{self.model} is overloaded")
        return f"reasoning from {self.model}\nProbability: 40%"


def check(condition: bool, message: str) -> None:
    print(("PASS " if condition else "FAIL ") + message)
    if not condition:
        raise SystemExit(1)


def set_keys(**values: str) -> None:
    for key in KEYS:
        os.environ.pop(key, None)
    os.environ.update(values)


def chains(members: list) -> list[list[str]]:
    return [[llm.model for llm in member.chain] for member in members]


def test_roster_follows_keys() -> None:
    gate = main.CallGate()
    set_keys()
    check(
        main.build_forecasters(gate) == [] and main.build_parser(gate) is None,
        "no keys -> nobody forecasts or parses",
    )

    set_keys(GROQ_API_KEY="x", OPENROUTER_API_KEY="x")
    check(main.build_forecasters(gate) == [], "Groq and OpenRouter keys alone -> nobody forecasts")
    check(
        [llm.model for llm in main.build_parser(gate).chain]
        == ["groq/openai/gpt-oss-20b", "openrouter/openrouter/free"],
        "but they can parse",
    )
    os.environ["ALLOW_WEAK_FORECASTERS"] = "true"
    check(
        chains(main.build_forecasters(gate))
        == [
            ["groq/openai/gpt-oss-120b", "openrouter/openrouter/free"],
            ["openrouter/openrouter/free", "groq/openai/gpt-oss-120b"],
        ],
        "ALLOW_WEAK_FORECASTERS=true lets them forecast",
    )

    set_keys(GEMINI_API_KEY="x")
    check(
        chains(main.build_forecasters(gate))
        == [[HYDROGEN, FLASH, OLD_FLASH], [FLASH, HYDROGEN, OLD_FLASH]],
        "Gemini key -> two members that swap the first two models",
    )
    check(
        [llm.model for llm in main.build_parser(gate).chain]
        == ["gemini/gemini-3.5-flash-lite", "gemini/gemini-3.1-flash-lite"],
        "Gemini key -> the two small Gemini models parse",
    )

    set_keys(GEMINI_API_KEY="x", GROQ_API_KEY="x", OPENROUTER_API_KEY="x")
    check(
        chains(main.build_forecasters(gate))
        == [[HYDROGEN, FLASH, OLD_FLASH], [FLASH, HYDROGEN, OLD_FLASH]],
        "all keys -> still only Gemini forecasts",
    )
    check(
        [llm.model for llm in main.build_parser(gate).chain]
        == [
            "gemini/gemini-3.5-flash-lite",
            "groq/openai/gpt-oss-20b",
            "gemini/gemini-3.1-flash-lite",
            "openrouter/openrouter/free",
        ],
        "all keys -> the parser chain crosses three providers",
    )

    set_keys(
        OPENROUTER_API_KEY="x",
        FORECAST_MODELS="openrouter/google/gemini-4-carbon, gemini/gemini-3.8-flash",
    )
    check(
        chains(main.build_forecasters(gate)) == [["openrouter/google/gemini-4-carbon"]],
        "FORECAST_MODELS replaces the roster and drops models without a key",
    )
    set_keys()


def test_chain_falls_back_and_rests() -> None:
    gate = main.CallGate()
    limited = FakeLlm("gemini/limited", "rate")
    broken = FakeLlm("gemini/broken", "other")
    good = FakeLlm("gemini/good")
    chain = main.ChainLlm([limited, broken, good], gate)

    async def scenario() -> None:
        for _ in range(4):
            text, model = await chain.invoke_and_name_model("p")
            check(
                model == "gemini/good" and "Probability: 40%" in text,
                "the first model that answers wins",
            )
        check(
            limited.calls == 2,
            f"a model that answers 429 twice rests for the run (called {limited.calls} times)",
        )
        check(broken.calls == 4, "a model that fails for another reason is tried every time")
        check(
            await chain.invoke("p") == "reasoning from gemini/good\nProbability: 40%",
            "invoke() returns the text alone",
        )
        dead = main.ChainLlm([FakeLlm("groq/x", "other"), FakeLlm("gemini/y", "other")], gate)
        try:
            await dead.invoke("p")
        except RuntimeError as error:
            check(
                "groq/x" in str(error) and "gemini/y" in str(error),
                "a dead chain raises and names every model",
            )
            return
        check(False, "a dead chain should raise")

    asyncio.run(scenario())
    check(
        chain.to_dict() == {"chain": ["gemini/limited", "gemini/broken", "gemini/good"]},
        "the comment metadata lists the chain",
    )


def test_gate_spaces_calls() -> None:
    main._MIN_SECONDS_BETWEEN_CALLS["gemini"] = 0.3
    gate = main.CallGate()
    one, other = FakeLlm("gemini/a"), FakeLlm("gemini/b")

    async def scenario() -> float:
        start = time.perf_counter()
        await asyncio.gather(*(gate.call(one, "p") for _ in range(3)), gate.call(other, "p"))
        return time.perf_counter() - start

    elapsed = asyncio.run(scenario())
    check(
        0.6 <= elapsed < 1.5,
        f"3 calls to one model are spaced and another model does not wait (took {elapsed:.2f} s)",
    )
    main._MIN_SECONDS_BETWEEN_CALLS["gemini"] = 0.0


def test_members_take_turns() -> None:
    gate = main.CallGate()
    bot = main.FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=3,
        enable_summarize_research=False,
        llms={
            "default": "openrouter/x",
            "summarizer": "openrouter/x",
            "researcher": "no_research",
            "parser": "openrouter/x",
        },
    )
    bot._members = [
        main.ChainLlm([FakeLlm("gemini/a")], gate),
        main.ChainLlm([FakeLlm("gemini/b")], gate),
    ]
    bot._member_calls = {}

    async def scenario() -> None:
        first = SimpleNamespace(page_url="https://example/q1", id_of_question=1)
        texts = await asyncio.gather(*(bot._invoke_member(first, "p") for _ in range(3)))
        used = sorted(text.rsplit("(Model: ", 1)[1].rstrip(")") for text in texts)
        check(
            used == ["gemini/a", "gemini/a", "gemini/b"],
            f"3 predictions alternate between the 2 members: {used}",
        )
        sibling = SimpleNamespace(page_url="https://example/q1", id_of_question=2)
        text = await bot._invoke_member(sibling, "p")
        check(
            text.endswith("(Model: gemini/a)"),
            "a sub-question of the same page starts again at the first member",
        )

    asyncio.run(scenario())


def test_research_helpers() -> None:
    question = SimpleNamespace(
        resolution_criteria=(
            "Resolves per [FRED](https://fred.stlouisfed.org/series/MORTGAGE30US), "
            "see https://example.org/data."
        ),
        fine_print="Details at https://www.metaculus.com/questions/1/ and https://example.org/data",
        background_info="Context: https://a.example/1 https://b.example/2 https://c.example/3",
    )
    check(
        main._source_urls(question)
        == [
            "https://fred.stlouisfed.org/series/MORTGAGE30US",
            "https://example.org/data",
            "https://a.example/1",
        ],
        "pages named in the question: resolution criteria first, no duplicates, "
        "no Metaculus links, at most 3",
    )
    empty = SimpleNamespace(resolution_criteria=None, fine_print=None, background_info=None)
    check(main._source_urls(empty) == [], "a question without links names no page")
    query = main._headline_query(
        "Will the Fed raise its median projection for the year-end 2027 federal funds "
        "rate at the December 2026 FOMC meeting?"
    )
    check(
        query == "Fed raise median projection year-end 2027 federal funds rate",
        f"the headline query keeps the keywords: {query!r}",
    )


if __name__ == "__main__":
    test_roster_follows_keys()
    test_chain_falls_back_and_rests()
    test_gate_spaces_calls()
    test_members_take_turns()
    test_research_helpers()
    print("ALL PASSED")
