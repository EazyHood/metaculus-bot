"""Runs the whole bot, start to finish, with no key and no real service.

main.main() is the same entry point that GitHub Actions calls. Here it talks to a
local stand-in for the Metaculus API, Tavily and Google News, and the models are
replaced where forecasting-tools would call a provider. Every model call takes a few
milliseconds, so concurrent predictions queue the way real ones do. Any connection
that leaves this machine fails the test.

Run from the repo root:  python tests_local/test_end_to_end.py
"""

import contextlib
import io
import logging
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from fake_services import (  # noqa: E402
    NEXT_SEASON_ID,
    SEASON_ID,
    FakeServices,
    _iso,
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
    "GITHUB_ACTIONS",
    "RESEARCH_CACHE_FILE",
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
# no pause before retrying the account check, and one try per model instead of a
# retry after a random wait.
main._MIN_SECONDS_BETWEEN_CALLS = {"gemini": 0.0, "groq": 0.0, "openrouter": 0.0}
main._MIN_SECONDS_BY_MODEL = {}
main._ACCOUNT_RETRY_SECONDS = 0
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
NUMERIC_OPEN_BELOW = "net outlays by the US government"  # question 46451, range 4M-10M, open lower bound


def check(condition: bool, message: str) -> None:
    print(("PASS " if condition else "FAIL ") + message)
    if not condition:
        raise SystemExit(1)


def run(argv: list[str], keys: dict[str, str], fail_models=None, failure="429", rewrite=None):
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
    calls = install_fake_models(fail_models, failure=failure, rewrite=rewrite)
    try:
        code = main.main(argv)
    except SystemExit as exit_signal:
        code = exit_signal.code
    return code, calls


def forecasts_posted() -> list:
    return [item for body in services.posted(FORECAST) for item in body]


def tournaments_asked() -> list[str]:
    return [params.get("tournaments", [""])[0] for method, path, params in services.requests
            if method == "GET" and path == "/api/posts/"]


FULL = {
    "METACULUS_TOKEN": "not-a-real-token",
    "GEMINI_API_KEY": "not-a-real-key",
    "TAVILY_API_KEY": "not-a-real-key",
}
EVERY_KEY = {**FULL, "GROQ_API_KEY": "not-a-real-key", "OPENROUTER_API_KEY": "not-a-real-key"}


def test_testing_area_publishes_every_type() -> None:
    code, calls = run(["--mode", "test_questions"], FULL)
    forecasts = forecasts_posted()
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
    extracted = [url for method, path, body in services.requests if path == "/tavily/extract" for url in body["urls"]]
    check("https://en.wikipedia.org/wiki/Electoral_College_(United_States)" in extracted,
          "a link written with escaped parentheses reaches Tavily whole")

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
    asked_for = tournaments_asked()
    check(code == 0, "tournament: exit code 0")
    check(asked_for == [str(SEASON_ID), "minibench"],
          f"asks the season found in the API and MiniBench, in that order: {asked_for}")
    check(str(NEXT_SEASON_ID) not in asked_for, "a season that has not started is left alone")
    check(len(forecasts_posted()) == 2, "2 forecasts: the question already answered is skipped")

    os.environ["TOURNAMENT_IDS"] = "minibench"
    services.requests.clear()
    install_fake_models()
    main.main([])
    check(tournaments_asked() == ["minibench"], "TOURNAMENT_IDS replaces the list")


def test_a_season_with_another_name_is_found() -> None:
    services.extra_tournaments = [{
        "id": 40001, "slug": "futureeval-winter-2027", "type": "tournament",
        "bot_leaderboard_status": "bots_only", "start_date": _iso(-1),
        "forecasting_end_date": _iso(100), "close_date": _iso(160),
    }]
    run([], FULL)
    services.extra_tournaments = []
    check("40001" in tournaments_asked(), "a bots-only tournament with an unusual slug counts as a season")

    real_tournaments = services.tournaments
    services.tournaments = lambda: [t for t in real_tournaments() if t["id"] != SEASON_ID]
    summary = os.path.join(HERE, "_summary_noseason.md")
    if os.path.exists(summary):
        os.remove(summary)
    code, _ = run([], {**FULL, "GITHUB_STEP_SUMMARY": summary})
    services.tournaments = real_tournaments
    text = open(summary, encoding="utf-8").read()
    os.remove(summary)
    check(code == 0 and "no seasonal bot tournament open today" in text,
          "with no season open, the run page says so")


def test_dry_run_publishes_nothing() -> None:
    code, calls = run(["--mode", "test_questions", "--dry-run"], FULL)
    check(code == 0, "dry run: exit code 0")
    check(len(calls) == 60, f"dry run still forecasts and parses: 60 model calls (got {len(calls)})")
    check(not services.posted(FORECAST) and not services.posted(COMMENT), "dry run posts no forecast and no comment")


def test_a_failing_model_rests() -> None:
    for failure in ("429", "timeout", "503"):
        code, calls = run(["--mode", "test_questions"], FULL, fail_models={HYDROGEN}, failure=failure)
        asked = [model for model, kind in calls if kind == "forecast"]
        check(code == 0 and len(forecasts_posted()) == 10,
              f"{failure}: with the first model failing, all 10 questions still get a forecast")
        check(asked.count(HYDROGEN) == 2,
              f"{failure}: the model fails twice and then rests, even for the predictions already queued behind it "
              f"(asked {asked.count(HYDROGEN)} times)")
        check(asked.count(FLASH) == 30, f"{failure}: its fallback answers every prediction")

    code, calls = run(["--mode", "test_questions"], FULL, fail_models={HYDROGEN}, failure="400")
    asked = [model for model, kind in calls if kind == "forecast"]
    check(code == 0 and asked.count(HYDROGEN) == 20,
          "a 400 about one request does not rest the model: every prediction still tries it first")


def test_weak_models_never_forecast() -> None:
    code, calls = run(["--mode", "test_questions"], EVERY_KEY, fail_models={HYDROGEN, FLASH, OLD_FLASH})
    asked = {model for model, kind in calls if kind == "forecast"}
    check(code == 1, "when every Gemini model fails, the run is reported as failed")
    check(not services.posted(FORECAST) and not services.posted(COMMENT), "and nothing is published")
    check(asked <= {HYDROGEN, FLASH, OLD_FLASH}, f"Groq and OpenRouter are never asked to forecast: {asked}")

    code, calls = run(["--mode", "test_questions"], {"METACULUS_TOKEN": "x", "GROQ_API_KEY": "x", "OPENROUTER_API_KEY": "x"})
    check(code == 1 and not calls, "without a Gemini key the bot stops before asking anything")
    check(not services.posted(FORECAST), "and publishes nothing")


def test_one_bad_prediction_fails_alone() -> None:
    """An option name that is not an option fails that prediction alone, and two
    percentiles pinned to the open lower bound (which forecasting-tools cannot turn
    into a CDF) are spread apart instead of failing the question."""
    seen = {"choice": 0, "numeric": 0}

    def rewrite(kind, prompt, answer):
        if kind == "parse" and "PredictedOptionList" in prompt.split("General instructions", 1)[0]:
            seen["choice"] += 1
            if seen["choice"] == 1:  # the parser misspells an option once
                return answer.replace('"option_name": "', '"option_name": "Option: the ', 1)
        if kind == "forecast" and NUMERIC_OPEN_BELOW in prompt:
            seen["numeric"] += 1
            if seen["numeric"] == 1:  # the model pins two percentiles to the open lower bound
                return "Percentile 10: 4000000\nPercentile 20: 4000000\nPercentile 40: 5000000\n" \
                       "Percentile 60: 6000000\nPercentile 80: 7000000\nPercentile 90: 8000000"
        return answer

    code, _ = run(["--mode", "test_questions"], FULL, rewrite=rewrite)
    forecasts = forecasts_posted()
    check(seen["choice"] >= 3 and seen["numeric"] >= 3, f"both bad answers were given ({seen})")
    check(code == 0 and len(forecasts) == 10,
          f"an unknown option name and percentiles the library cannot use do not fail the question: "
          f"10 forecasts (got {len(forecasts)})")
    numeric = [item for item in forecasts if item.get("continuous_cdf") and item["question"] == 46451]
    check(len(numeric) == 1, "the numeric question with the repeated percentiles is published")
    choice = [item for item in forecasts if item.get("probability_yes_per_category")]
    options = set(choice[0]["probability_yes_per_category"]) if choice else set()
    check(options == {"Democratic Party", "Republican Party", "Other"},
          f"the multiple-choice forecast uses the question's own option names: {sorted(options)}")


def test_letters_for_options_are_mapped() -> None:
    """The template asks for "Option_A: Probability_A", so a parser can answer with
    letters. Metaculus refuses a forecast that does not name its own options."""

    def letters(kind, prompt, answer):
        if kind == "parse" and "PredictedOptionList" in prompt.split("General instructions", 1)[0]:
            for index, name in enumerate(("Democratic Party", "Republican Party", "Other")):
                answer = answer.replace(f'"option_name": "{name}"', f'"option_name": "Option_{"ABC"[index]}"')
        return answer

    code, _ = run(["--mode", "test_questions"], FULL, rewrite=letters)
    choice = [item for item in forecasts_posted() if item.get("probability_yes_per_category")]
    check(code == 0 and len(choice) == 1
          and set(choice[0]["probability_yes_per_category"]) == {"Democratic Party", "Republican Party", "Other"},
          "answers that name the options Option_A, Option_B, Option_C are published under the real names")


def test_credentials_in_research_are_redacted() -> None:
    fake_key = "AIza" + "Q" * 35
    services.tavily_content = f"A map https://maps.googleapis.com/maps/api/staticmap?key={fake_key} of the area."
    run(["--mode", "test_questions"], FULL)
    services.tavily_content = "Something relevant happened. " * 5
    comments = services.posted(COMMENT)
    rejected = [body for method, path, body in services.requests if path == COMMENT]
    check(len(comments) == 10 and all(fake_key not in c["text"] for c in comments)
          and any("[redacted]" in c["text"] for c in comments) and len(rejected) == 10,
          "a key-shaped string quoted in the research is redacted, so Metaculus accepts all 10 comments")


def test_research_is_kept_between_runs() -> None:
    cache = os.path.join(HERE, "_research_cache.json")
    if os.path.exists(cache):
        os.remove(cache)
    code, _ = run(["--mode", "test_questions"], {**FULL, "RESEARCH_CACHE_FILE": cache},
                  fail_models={HYDROGEN, FLASH, OLD_FLASH})
    first_searches = len([1 for _, path, _ in services.requests if path == "/tavily/search"])
    check(code == 1 and not forecasts_posted() and os.path.exists(cache),
          "a run where no model answers publishes nothing but keeps what it researched")
    code, _ = run(["--mode", "test_questions"], {**FULL, "RESEARCH_CACHE_FILE": cache})
    second_searches = len([1 for _, path, _ in services.requests if path.startswith("/tavily")])
    os.remove(cache)
    check(first_searches > 0 and second_searches == 0 and len(forecasts_posted()) == 10,
          f"the next run reuses it: 10 forecasts and no Tavily credit spent again "
          f"({first_searches} searches, then {second_searches})")


def test_no_research_when_no_model_can_answer() -> None:
    code, _ = run([], FULL, fail_models={HYDROGEN, FLASH, OLD_FLASH})
    by_tournament = [params.get("tournaments", [""])[0] for method, path, params in services.requests
                     if method == "GET" and path == "/api/posts/"]
    searches = [body["query"] for method, path, body in services.requests if path == "/tavily/search"]
    check(code == 1 and by_tournament == [str(SEASON_ID), "minibench"],
          "with every Gemini model failing, both tournaments are still read")
    check(len(searches) == 2,
          f"but once every model is resting, the MiniBench question is not researched ({len(searches)} searches)")


def test_metaculus_cup_mode() -> None:
    code, _ = run(["--mode", "metaculus_cup"], FULL)
    asked = tournaments_asked()
    check(code == 0 and asked == [str(MetaculusClient.CURRENT_METACULUS_CUP_ID)],
          f"metaculus_cup mode reads the current Metaculus Cup ({asked})")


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


def test_missing_or_bad_token_stops_the_run() -> None:
    code, calls = run([], {"GEMINI_API_KEY": "x"})
    check(code == 1 and not calls and not services.requests, "no METACULUS_TOKEN: stops before any request")
    code, calls = run([], {**FULL, "GEMINI_API_KEY": "AIza​key"})
    check(code == 1 and not calls and not services.requests,
          "a key with an invisible character stops the run before any request")


def test_an_optional_key_with_a_space_is_dropped() -> None:
    code, _ = run(["--mode", "test_questions"], {**FULL, "TAVILY_API_KEY": "tvly-key "})
    comments = services.posted(COMMENT)
    tavily = [path for _, path, _ in services.requests if path.startswith("/tavily")]
    check(code == 0 and len(comments) == 10 and not tavily and all("Google News" in c["text"] for c in comments),
          "a Tavily key stored with a trailing space is ignored: the bot forecasts with Google News")


def test_the_account_is_checked() -> None:
    services.account = {"id": 5, "username": "a-person", "is_bot": False, "is_primary_bot": False}
    code, calls = run(["--mode", "test_questions"], FULL)
    check(code not in (0, None) and not calls, "a personal account's token stops the run before any model is asked")
    check(not services.posted(FORECAST) and not services.posted(COMMENT), "and nothing is published")

    services.account = {"id": 6, "username": "second-bot", "is_bot": True, "is_primary_bot": False}
    code, calls = run([], FULL)
    check(code not in (0, None) and not calls and not services.posted(FORECAST),
          "a secondary bot does not forecast in the tournaments, where it could not win")
    code, _ = run(["--mode", "test_questions"], FULL)
    check(code == 0 and len(forecasts_posted()) == 10, "but it may use the testing area")

    services.account = {"id": 999, "username": "test-bot", "is_bot": True, "is_primary_bot": True}
    services.account_status = 502
    code, calls = run([], FULL)
    services.account_status = 200
    asks = [path for _, path, _ in services.requests if path == "/api/users/me/"]
    check(code not in (0, None) and not calls and not services.posted(FORECAST),
          "when the account cannot be read, nothing is published in that run")
    check(len(asks) == 3, f"after three tries ({len(asks)})")


def test_public_log_has_no_forecasts() -> None:
    parses = {"count": 0, "binary": 0}

    def garbled_parse(kind, prompt, answer):
        # Parses that fail once, so the library retries and logs what it got: text
        # that is not JSON, a probability given as 37 instead of 0.37, and a 100%.
        if kind == "parse":
            parses["count"] += 1
            if parses["count"] == 1:
                return "I cannot turn this into JSON."
            if '"prediction_in_decimal"' in answer:
                parses["binary"] += 1
                if parses["binary"] == 1:
                    return '{"prediction_in_decimal": 37}'
                if parses["binary"] == 2:
                    return '{"prediction_in_decimal": 1.0}'
        return answer

    captured = io.StringIO()
    handler = logging.StreamHandler(captured)
    handler.setLevel(logging.DEBUG)
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            code, _ = run(["--mode", "test_questions"], {**FULL, "GITHUB_ACTIONS": "true"},
                          rewrite=garbled_parse)
    finally:
        root.removeHandler(handler)
        for each in root.handlers:
            each.filters = [f for f in each.filters if not isinstance(f, main.PublicLogFilter)]
    text = captured.getvalue()
    check(code == 0 and len(forecasts_posted()) == 10, "in GitHub Actions the run still publishes")
    check("hidden in the public log" in text,
          "a failed parse was logged, with the model's text hidden")
    leaks = [mark for mark in ("Probability: 37%", "with prediction:", "Final Prediction", "Percentile 10:",
                               "Option_A", "(a) Some time is left", "input_value", "Value: 1.0",
                               "adjusting to 0.999", "Percentile(")
             if mark in text]
    check(not leaks, f"and the log shows no forecast and no reasoning ({leaks})")
    check("https://www.metaculus.com/questions/" in text, "but it lists the questions it answered")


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
        test_a_season_with_another_name_is_found,
        test_dry_run_publishes_nothing,
        test_a_failing_model_rests,
        test_weak_models_never_forecast,
        test_one_bad_prediction_fails_alone,
        test_letters_for_options_are_mapped,
        test_credentials_in_research_are_redacted,
        test_research_is_kept_between_runs,
        test_no_research_when_no_model_can_answer,
        test_metaculus_cup_mode,
        test_research_survives_without_tavily,
        test_publishing_error_is_reported,
        test_missing_or_bad_token_stops_the_run,
        test_an_optional_key_with_a_space_is_dropped,
        test_the_account_is_checked,
        test_public_log_has_no_forecasts,
        test_job_summary_leaves_forecasts_out,
    ):
        started = time.perf_counter()
        test()
        print(f"     ({test.__name__}: {time.perf_counter() - started:.0f} s)")
    check(not outbound_attempts, f"nothing tried to leave this machine: {outbound_attempts}")
    services.stop()
    print("ALL PASSED")
