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
        if self.fail == "overload":
            raise RuntimeError(f"503 UNAVAILABLE: {self.model} is overloaded")
        if self.fail == "timeout":
            raise RuntimeError("litellm.Timeout: Connection timed out after 180.0 seconds")
        if self.fail:
            raise RuntimeError(f"400 INVALID_ARGUMENT: the request to {self.model} is not valid")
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
    slow = FakeLlm("gemini/slow", "timeout")
    busy = FakeLlm("gemini/busy", "overload")
    broken = FakeLlm("gemini/broken", "other")
    good = FakeLlm("gemini/good")
    chain = main.ChainLlm([limited, slow, busy, broken, good], gate)

    async def scenario() -> None:
        for _ in range(4):
            text, model = await chain.invoke_and_name_model("p")
            check(
                model == "gemini/good" and "Probability: 40%" in text,
                "the first model that answers wins",
            )
        for model, what in ((limited, "429"), (slow, "a timeout"), (busy, "503 overloaded")):
            check(
                model.calls == 2,
                f"a model that answers {what} twice rests for the run (called {model.calls} times)",
            )
        check(broken.calls == 4, "a model that rejects one request (400) is still tried every time")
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
        chain.to_dict()
        == {"chain": ["gemini/limited", "gemini/slow", "gemini/busy", "gemini/broken", "gemini/good"]},
        "the comment metadata lists the chain",
    )


def test_rest_is_checked_inside_the_queue() -> None:
    """Predictions queue on a model's lock before its first answer comes back. Once
    it has failed twice, the ones still waiting must skip it instead of each paying
    for another failure (or another timeout)."""
    gate = main.CallGate()
    failing = FakeLlm("gemini/failing", "timeout")
    good = FakeLlm("gemini/good")

    async def scenario() -> list[str]:
        chains = [main.ChainLlm([failing, good], gate) for _ in range(8)]
        answers = await asyncio.gather(*(chain.invoke_and_name_model("p") for chain in chains))
        return [model for _, model in answers]

    models = asyncio.run(scenario())
    check(failing.calls == 2, f"8 queued predictions call the failing model only twice (called {failing.calls} times)")
    check(models == ["gemini/good"] * 8, "and all 8 get their answer from the next model")


def test_option_names_are_matched() -> None:
    from forecasting_tools import PredictedOption, PredictedOptionList

    def answer(*pairs):
        return PredictedOptionList(
            predicted_options=[PredictedOption(option_name=n, probability=p) for n, p in pairs]
        )

    options = ["≥1,670 mil. & ≤1,725 mil.", "Ben’imana", "December 12–31, 2026"]
    matched = main._match_options(
        answer((">=1,670 mil. & <=1,725 mil.", 0.5), ("Ben'imana", 0.3), ("december 12-31, 2026", 0.2)),
        options,
    )
    check([o.option_name for o in matched.predicted_options] == options,
          "spelling differences (≥ as >=, quotes, dashes, case) map to the exact option names")
    matched = main._match_options(answer(("Option_A", 0.6), ("Option: B", 0.4)), ["A", "B", "C"])
    got = [(o.option_name, o.probability) for o in matched.predicted_options]
    check([name for name, _ in got] == ["A", "B", "C"]
          and abs(got[0][1] - 0.6) < 0.002 and abs(got[1][1] - 0.4) < 0.002 and got[2][1] < 0.002,
          f"an 'Option' prefix is dropped and an option the parser left out is added near 0: {got}")
    matched = main._match_options(answer(("A", 0.2), ("Option_B", 0.5), ("c)", 0.3)), ["Yes", "No", "Maybe"])
    check([(o.option_name, round(o.probability, 2)) for o in matched.predicted_options]
          == [("Yes", 0.2), ("No", 0.5), ("Maybe", 0.3)],
          "letters (A, Option_B, c)) map to the options in their order")
    matched = main._match_options(answer(("B", 0.7), ("A", 0.3)), ["A", "B"])
    check([(o.option_name, round(o.probability, 2)) for o in matched.predicted_options] == [("A", 0.3), ("B", 0.7)],
          "when the options are letters themselves, the names are taken as they are")
    for bad, what in ((answer(("0", 0.5), ("1 seat", 0.5)), "a name that is not an option"),
                      (answer(("0", 0.5), ("0 ", 0.5)), "an option given twice")):
        try:
            main._match_options(bad, ["0", "1"])
        except ValueError:
            check(True, f"{what} fails that prediction")
        else:
            check(False, f"{what} should fail that prediction")


def test_repeated_percentiles_are_spread() -> None:
    import json as json_module
    from forecasting_tools import NumericDistribution, Percentile
    from forecasting_tools.data_models.data_organizer import DataOrganizer

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "bot_testing_area_posts.json")
    posts = json_module.load(open(path, encoding="utf-8"))["results"]
    question = DataOrganizer.get_question_from_post_json(next(p for p in posts if p["id"] == 46224))
    pinned = [4000000, 4000000, 5000000, 6000000, 7000000, 8000000]
    value = NumericDistribution.from_question(
        [Percentile(percentile=q, value=v) for q, v in zip((0.1, 0.2, 0.4, 0.6, 0.8, 0.9), pinned)], question)
    try:
        value.get_cdf()
        check(False, "the pinned answer should break forecasting-tools 0.3.7 (the test needs a broken case)")
    except Exception:
        pass
    repaired = main._repair_distribution(value, question)
    check(len(repaired.get_cdf()) > 0 and repaired.declared_percentiles[1].value > repaired.declared_percentiles[0].value,
          "two percentiles pinned to the open lower bound are spread apart, and the CDF builds")
    healthy = NumericDistribution.from_question(
        [Percentile(percentile=q, value=v) for q, v in zip((0.1, 0.2, 0.4, 0.6, 0.8, 0.9),
                                                            [4100000, 4500000, 5000000, 6000000, 7000000, 8000000])],
        question)
    check(main._repair_distribution(healthy, question) is healthy, "a healthy answer is left untouched")


def test_research_cache_file() -> None:
    import tempfile
    import time as time_module

    path = os.path.join(tempfile.mkdtemp(), "cache.json")
    check(main.load_research_cache(path) == {} and main.load_research_cache(None) == {},
          "no cache file: an empty cache")
    fresh = {"at": time_module.time(), "text": "news"}
    old = {"at": time_module.time() - 7 * 3600, "text": "old news"}
    main.save_research_cache(path, {"q1": fresh, "q2": old})
    check(main.load_research_cache(path) == {"q1": fresh}, "research older than 6 hours is dropped")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("not json")
    check(main.load_research_cache(path) == {}, "a damaged cache file is ignored")
    question = SimpleNamespace(id_of_question=7, question_text="Q?", resolution_criteria="R", fine_print="F")
    changed = SimpleNamespace(id_of_question=7, question_text="Q?", resolution_criteria="R2", fine_print="F")
    check(main._research_key(question) != main._research_key(changed),
          "a question whose criteria change gets new research")


def test_is_strike() -> None:
    cases = {
        "429 RESOURCE_EXHAUSTED": True,
        "litellm.Timeout: timed out": True,
        "503 UNAVAILABLE: overloaded": True,
        "litellm.InternalServerError: 500": True,
        "litellm.APIConnectionError: Server disconnected": True,
        "400 INVALID_ARGUMENT": False,
        "LLM answer is an empty string": False,
    }
    for text, expected in cases.items():
        check(main._is_strike(RuntimeError(text)) is expected, f"is a strike: {text!r} -> {expected}")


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
    check(
        main._source_urls(SimpleNamespace(
            resolution_criteria=r"the [Electoral College](https://en.wikipedia.org/wiki/Electoral_College_\(United_States\)), and"
            " [Mercury](https://en.wikipedia.org/wiki/Mercury_(planet)) or https://example.org/some\_page.",
            fine_print=None, background_info=None))
        == ["https://en.wikipedia.org/wiki/Electoral_College_(United_States)",
            "https://en.wikipedia.org/wiki/Mercury_(planet)", "https://example.org/some_page"],
        "links with escaped or nested parentheses and escaped underscores come out whole",
    )
    check(
        main._headline_query("Will Recep Tayyip Erdoğan visit São Paulo?") == "Recep Tayyip Erdoğan visit São Paulo",
        "the headline query keeps letters with accents",
    )
    secret = "AIza" + "x" * 35
    check(
        main._redact_credentials(f"see https://maps.example/?key={secret} and hf\_" + "a" * 31)
        == "see https://maps.example/?key=[redacted] and [redacted]",
        "key-shaped strings are redacted, also when markdown escapes them",
    )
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
    test_rest_is_checked_inside_the_queue()
    test_members_take_turns()
    test_option_names_are_matched()
    test_repeated_percentiles_are_spread()
    test_research_cache_file()
    test_is_strike()
    test_research_helpers()
    print("ALL PASSED")
