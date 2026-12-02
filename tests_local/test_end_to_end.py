"""Runs the whole bot, start to finish, with no key and no real service.

main.main() is the same entry point that GitHub Actions calls. Here it talks to a
local stand-in for the Metaculus API, Tavily and Google News, and the models are
replaced where forecasting-tools would call a provider. Any connection that leaves
this machine fails the test.

Run from the repo root:  python tests_local/test_end_to_end.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from fake_services import (  # noqa: E402
    NEXT_SEASON_ID,
    SEASON_ID,
    FakeServices,
    block_the_internet,
    install_fake_models,
)

ALL_KEYS = (
    "METACULUS_TOKEN",
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "TAVILY_API_KEY",
    "FORECAST_MODELS",
    "ALLOW_WEAK_FORECASTERS",
    "TOURNAMENT_IDS",
    "PREDICTIONS_PER_QUESTION",
    "GITHUB_STEP_SUMMARY",
)
for name in ALL_KEYS:
    os.environ.pop(name, None)
# litellm would otherwise download its price list when it is imported.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

outbound_attempts = block_the_internet()
services = FakeServices()
BASE = services.start()
os.environ["METACULUS_API_BASE_URL"] = f"{BASE}/api"
os.environ["TAVILY_API_BASE_URL"] = f"{BASE}/tavily"
os.environ["GOOGLE_NEWS_RSS_URL"] = f"{BASE}/gnews"

import main  # noqa: E402
from forecasting_tools import MetaculusClient  # noqa: E402

# No waiting in tests: no gap between calls, no pause between Metaculus requests,
# and one try per model instead of a retry after a random wait.
main._MIN_SECONDS_BETWEEN_CALLS = {"gemini": 0.0, "groq": 0.0, "openrouter": 0.0}
main._MIN_SECONDS_BY_MODEL = {}
MetaculusClient._sleep_between_requests = lambda self: None
_real_llm = main._llm


def _quick_llm(model: str):
    llm = _real_llm(model)
    llm.allowed_tries = 1
    return llm


main._llm = _quick_llm

FORECAST = "/api/questions/forecast/"
COMMENT = "/api/comments/create/"
HYDROGEN = "gemini/gemini-4-hydrogen"
FLASH = "gemini/gemini-3.8-flash"
OLD_FLASH = "gemini/gemini-3.6-flash"


def check(condition: bool, message: str) -> None:
    print(("PASS " if condition else "FAIL ") + message)
    if not condition:
        raise SystemExit(1)


def run(argv: list[str], keys: dict[str, str], fail_models: set[str] | None = None):
    """One bot run. Returns (exit code, model calls)."""
    for name in ALL_KEYS:
        os.environ.pop(name, None)
    os.environ.update(keys)
    # GitHub passes an unset repository variable as an empty string.
    os.environ.setdefault("PREDICTIONS_PER_QUESTION", "")
    os.environ.setdefault("FORECAST_MODELS", "")
    os.environ.setdefault("TOURNAMENT_IDS", "")
    services.requests.clear()
    services.unexpected.clear()
    calls = install_fake_models(fail_models)
    try:
        code = main.main(argv)
    except SystemExit as exit_signal:
        code = exit_signal.code
    return code, calls


FULL = {
    "METACULUS_TOKEN": "not-a-real-token",
    "GEMINI_API_KEY": "not-a-real-key",
    "TAVILY_API_KEY": "not-a-real-key",
}
EVERY_KEY = {**FULL, "GROQ_API_KEY": "not-a-real-key", "OPENROUTER_API_KEY": "not-a-real-key"}


def test_testing_area_publishes_every_type() -> None:
    code, calls = run(["--mode", "test_questions"], FULL)
    forecasts = [item for body in services.posted(FORECAST) for item in body]
    comments = services.posted(COMMENT)
    check(code == 0, "test_questions: exit code 0")
    check(len(forecasts) == 10, f"10 forecasts posted, one per open question (got {len(forecasts)})")
    check(len(comments) == 10, f"10 comments posted (got {len(comments)})")
    check(all(comment["is_private"] for comment in comments), "every comment is private")
    check(all("(Model: gemini/" in comment["text"] for comment in comments), "every comment names its models")
    check(
        all("Recent news (Tavily" in comment["text"] for comment in comments),
        "every comment carries the research",
    )
    check(
        any("Pages named in the question" in comment["text"] for comment in comments),
        "pages named in a question are fetched",
    )

    binary = [item for item in forecasts if item.get("probability_yes") is not None]
    choice = [item for item in forecasts if item.get("probability_yes_per_category")]
    curves = [item for item in forecasts if item.get("continuous_cdf")]
    check(len(binary) == 3 and all(abs(item["probability_yes"] - 0.37) < 1e-9 for item in binary),
          "3 binary forecasts carry the median of the three answers (0.37)")
    check(len(choice) == 1 and abs(sum(choice[0]["probability_yes_per_category"].values()) - 1) < 1e-6,
          "1 multiple-choice forecast, probabilities add up to 1")
    check(len(curves) == 6, f"6 numeric, discrete and date forecasts carry a CDF (got {len(curves)})")
    for item in curves:
        cdf = item["continuous_cdf"]
        rising = all(later >= earlier for earlier, later in zip(cdf, cdf[1:]))
        check(rising and 0 <= cdf[0] and cdf[-1] <= 1, f"question {item['question']}: CDF of {len(cdf)} points rises within 0..1")

    asked = [model for model, kind in calls if kind == "forecast"]
    check(len(asked) == 30, f"3 predictions per question: 30 forecast calls (got {len(asked)})")
    check(asked.count(HYDROGEN) == 20 and asked.count(FLASH) == 10,
          "the two Gemini models take turns: 20 calls and 10 calls")
    parsers = {model for model, kind in calls if kind == "parse"}
    check(parsers == {"gemini/gemini-3.5-flash-lite"}, f"answers are parsed by the small model only: {parsers}")
    check(not services.unexpected, f"no unknown endpoint was called: {services.unexpected}")


def test_tournament_mode_finds_the_season_and_skips_answered() -> None:
    code, _ = run([], FULL)
    asked_for = [params.get("tournaments", [""])[0] for method, path, params in services.requests
                 if method == "GET" and path == "/api/posts/"]
    check(code == 0, "tournament: exit code 0")
    check(asked_for == [str(SEASON_ID), "minibench"],
          f"asks the season found in the API and MiniBench, in that order: {asked_for}")
    check(str(NEXT_SEASON_ID) not in asked_for, "a season that has not started is left alone")
    forecasts = [item for body in services.posted(FORECAST) for item in body]
    check(len(forecasts) == 2, f"2 forecasts: the question already answered is skipped (got {len(forecasts)})")

    os.environ["TOURNAMENT_IDS"] = "minibench"
    services.requests.clear()
    install_fake_models()
    main.main([])
    asked_for = [params.get("tournaments", [""])[0] for method, path, params in services.requests
                 if method == "GET" and path == "/api/posts/"]
    check(asked_for == ["minibench"], "TOURNAMENT_IDS replaces the list")


def test_dry_run_publishes_nothing() -> None:
    code, calls = run(["--mode", "test_questions", "--dry-run"], FULL)
    check(code == 0, "dry run: exit code 0")
    check(len(calls) == 60, f"dry run still forecasts and parses: 60 model calls (got {len(calls)})")
    check(not services.posted(FORECAST) and not services.posted(COMMENT), "dry run posts no forecast and no comment")


def test_fallback_when_the_first_model_is_out() -> None:
    code, calls = run(["--mode", "test_questions"], FULL, fail_models={HYDROGEN})
    asked = [model for model, kind in calls if kind == "forecast"]
    forecasts = [item for body in services.posted(FORECAST) for item in body]
    check(code == 0 and len(forecasts) == 10, "with one model out of quota, all 10 questions still get a forecast")
    check(asked.count(HYDROGEN) == 2, f"a model that answers 429 twice rests for the run (asked {asked.count(HYDROGEN)} times)")
    check(asked.count(FLASH) == 30, "its fallback answers every prediction")


def test_weak_models_never_forecast() -> None:
    code, calls = run(["--mode", "test_questions"], EVERY_KEY, fail_models={HYDROGEN, FLASH, OLD_FLASH})
    asked = {model for model, kind in calls if kind == "forecast"}
    check(code == 1, "when every Gemini model fails, the run is reported as failed")
    check(not services.posted(FORECAST) and not services.posted(COMMENT), "and nothing is published")
    check(asked <= {HYDROGEN, FLASH, OLD_FLASH}, f"Groq and OpenRouter are never asked to forecast: {asked}")

    code, calls = run(["--mode", "test_questions"], {"METACULUS_TOKEN": "x", "GROQ_API_KEY": "x", "OPENROUTER_API_KEY": "x"})
    check(code == 1 and not calls, "without a Gemini key the bot stops before asking anything")
    check(not services.posted(FORECAST), "and publishes nothing")


def test_research_survives_without_tavily() -> None:
    services.tavily_status = 432
    code, _ = run(["--mode", "test_questions"], FULL)
    services.tavily_status = 200
    comments = services.posted(COMMENT)
    check(code == 0 and len(comments) == 10, "Tavily out of credits: all 10 forecasts are still published")
    check(all("Google News" in comment["text"] for comment in comments), "research falls back to Google News headlines")

    code, _ = run(["--mode", "test_questions"], {"METACULUS_TOKEN": "x", "GEMINI_API_KEY": "x"})
    comments = services.posted(COMMENT)
    check(code == 0 and all("Google News" in comment["text"] for comment in comments),
          "no Tavily key: Google News headlines only")
    tavily_calls = [path for _, path, _ in services.requests if path.startswith("/tavily")]
    check(not tavily_calls, "and Tavily is not called")


def test_publishing_error_is_reported() -> None:
    services.forecast_status = 403
    code, _ = run([], FULL)
    services.forecast_status = 201
    check(code == 1, "when Metaculus rejects every forecast, the run is reported as failed")


def test_missing_token_stops_the_run() -> None:
    code, calls = run([], {"GEMINI_API_KEY": "x"})
    check(code == 1 and not calls and not services.requests, "no METACULUS_TOKEN: stops before any request")


def test_personal_account_is_refused() -> None:
    services.account = {"id": 5, "username": "a-person", "is_bot": False}
    code, calls = run(["--mode", "test_questions"], FULL)
    services.account = {"id": 999, "username": "test-bot", "is_bot": True}
    check(code not in (0, None) and not calls, "a personal account's token stops the run before any model is asked")
    check(not services.posted(FORECAST) and not services.posted(COMMENT), "and nothing is published")


def test_job_summary_leaves_forecasts_out() -> None:
    summary = os.path.join(HERE, "_summary.md")
    if os.path.exists(summary):
        os.remove(summary)
    run([], {**FULL, "GITHUB_STEP_SUMMARY": summary})
    text = open(summary, encoding="utf-8").read()
    os.remove(summary)
    check("| https://www.metaculus.com/questions/" in text and "gemini/gemini-4-hydrogen" in text,
          "the run page lists each question and its models")
    check("37" not in text and "Probability" not in text, "and shows no forecast")


if __name__ == "__main__":
    import time

    for test in (
        test_testing_area_publishes_every_type,
        test_tournament_mode_finds_the_season_and_skips_answered,
        test_dry_run_publishes_nothing,
        test_fallback_when_the_first_model_is_out,
        test_weak_models_never_forecast,
        test_research_survives_without_tavily,
        test_publishing_error_is_reported,
        test_missing_token_stops_the_run,
        test_personal_account_is_refused,
        test_job_summary_leaves_forecasts_out,
    ):
        started = time.perf_counter()
        test()
        print(f"     ({test.__name__}: {time.perf_counter() - started:.0f} s)")
    check(not outbound_attempts, f"nothing tried to leave this machine: {outbound_attempts}")
    services.stop()
    print("ALL PASSED")
