"""
Runtime helpers for the template bot: environment validation, startup/result
banners, and suppression of noisy upstream warnings.

Kept separate from main.py so that file can focus on the bot's forecasting
logic. main_with_no_framework.py keeps its own inline copies on purpose --
it's meant to be a single-file reference implementation.
"""
from __future__ import annotations

import logging
import os
import re
import sys
import warnings
from typing import Any, Sequence


# Placeholder values shipped in .env.template. If a real env var still equals
# one of these the user forgot to replace it; we'd rather fail loudly here than
# inside the SDK three layers down.
_PLACEHOLDER_ENV_VALUES = {
    "1234567890",
    "REPLACE_ME",
    "your-token-here",
    "your-api-key-here",
}


# What forecasting-tools and pydantic quote when a parse fails: the model's text
# between ```, the parsed values (input_value=...), percentiles and probabilities.
_QUOTED_VALUES = re.compile(
    r"input_value=.*?(?=, input_type=|$)|Percentile\([^)]*\)|Value: [-0-9.e+]+|probability[\"']?: ?[-0-9.e+]+",
    re.S,
)


def hide_values(text: str) -> str:
    """The part of a message that can be public while a question is open: what comes
    before any quoted model text, with quoted values masked."""
    return _QUOTED_VALUES.sub("[hidden]", text.split("```", 1)[0])


def _is_real_env(name: str) -> bool:
    val = os.getenv(name)
    return bool(val and val.strip() and val.strip() not in _PLACEHOLDER_ENV_VALUES)


def silence_noisy_dependencies() -> None:
    """
    Quiet warnings from transitive deps that fire on import and confuse new
    users. Must be called *before* importing forecasting_tools.
    """
    warnings.filterwarnings(
        "ignore", message=r".*does not support cost tracking.*"
    )
    logging.getLogger("forecasting_tools.ai_models.model_tracker").setLevel(
        logging.ERROR
    )
    # Streamlit installs its own logger hierarchy; suppress via its own API.
    try:
        from streamlit.logger import set_log_level

        set_log_level("error")
    except ImportError:
        pass
    # LiteLLM is verbose at INFO; its WARNING level is enough for us.
    litellm_logger = logging.getLogger("LiteLLM")
    litellm_logger.setLevel(logging.WARNING)
    litellm_logger.propagate = False


def check_environment(strict: bool = True) -> None:
    """
    Verify METACULUS_TOKEN and at least one model key are set. On failure with
    strict=True, exits the process with a non-zero status.
    """
    problems: list[str] = []

    for name in (
        "METACULUS_TOKEN",
        "GEMINI_API_KEY",
        "TAVILY_API_KEY",
        "GROQ_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        value = os.getenv(name) or ""
        if value and (not value.isascii() or any(char.isspace() for char in value)):
            if name in ("METACULUS_TOKEN", "GEMINI_API_KEY"):
                problems.append(
                    f"{name} has a space or an invisible character: store it again."
                )
            else:
                # Without it the bot still forecasts (Tavily falls back to Google
                # News), so it is dropped rather than stopping every run.
                os.environ.pop(name)
                print(
                    f"⚠️  {name} has a space or an invisible character: it is ignored "
                    "in this run. Store it again.\n"
                )

    if not _is_real_env("METACULUS_TOKEN"):
        problems.append(
            "METACULUS_TOKEN is missing or still a placeholder. Create the bot "
            "account and copy its token at "
            "https://www.metaculus.com/accounts/settings/bots/"
        )

    has_llm_key = any(
        _is_real_env(k)
        for k in (
            "GEMINI_API_KEY",
            "GROQ_API_KEY",
            "OPENROUTER_API_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
        )
    )
    if not has_llm_key:
        problems.append(
            "No model key set. This bot forecasts with Gemini: set GEMINI_API_KEY "
            "(free, no card: https://aistudio.google.com/apikey)."
        )
    elif not _is_real_env("GEMINI_API_KEY") and not os.getenv("FORECAST_MODELS"):
        print(
            "⚠️  GEMINI_API_KEY is not set. The other free models score below a "
            "missed question (0) in this tournament, so they only parse answers "
            "unless ALLOW_WEAK_FORECASTERS=true.\n"
        )

    if not _is_real_env("TAVILY_API_KEY"):
        print(
            "⚠️  TAVILY_API_KEY is not set: research is limited to Google News "
            "headlines.\n"
        )

    if problems:
        print("❌  Setup problems:")
        for p in problems:
            print(f"    • {p}")
        if strict:
            sys.exit(1)


def print_startup_banner(run_mode: str, will_publish: bool) -> None:
    publish = "publish=yes" if will_publish else "publish=no (dry run)"
    print(f"🤖  Running mode={run_mode}, {publish}\n")


def print_run_summary_banner(
    forecast_reports: Sequence[Any],
    will_publish: bool,
    tournament_url: str | None = None,
) -> None:
    """
    End-of-run summary printed via print() (not logger) so it survives log
    filtering. Shows count, per-question URLs, and any failure tracebacks.
    If tournament_url is given, it's included as a footer link.
    """
    # Lazy import so this module is usable in contexts where forecasting_tools
    # isn't installed (e.g. unit tests of the banner format).
    from forecasting_tools import ForecastReport

    valid = [r for r in forecast_reports if isinstance(r, ForecastReport)]
    exceptions = [r for r in forecast_reports if isinstance(r, BaseException)]
    banner = "=" * 80

    print()
    print(banner)

    if not forecast_reports:
        print("ℹ️   No new questions to forecast on this run.")
        print(banner)
        print()
        return

    if valid and not exceptions:
        verb = "submitted" if will_publish else "produced (dry run)"
        print(f"🎉  Bot {verb} {len(valid)} forecast(s).")
    elif valid and exceptions:
        print(
            f"⚠️   Partial — {len(valid)} succeeded, {len(exceptions)} failed."
        )
    else:
        print(f"❌  All {len(exceptions)} attempt(s) failed.")

    if valid:
        print()
        for r in valid:
            note = f"  (with {len(r.errors)} minor error(s))" if r.errors else ""
            print(f"  ✅ {r.question.page_url}{note}")
        if will_publish and tournament_url:
            print(f"\n  Tournament: {tournament_url}")

    if exceptions:
        print()
        for exc in exceptions:
            # Quoted model text and values are left out: this output is public.
            msg = hide_values(str(exc))
            if len(msg) > 200:
                msg = msg[:200] + "..."
            print(f"  ❌ {type(exc).__name__}: {msg}")

    print(banner)
    print()


def write_job_summary(
    forecast_reports: Sequence[Any],
    will_publish: bool,
    run_mode: str,
    notes: Sequence[str] = (),
) -> None:
    """
    Adds a short table to the GitHub Actions run page: which questions were
    answered and by which models. The forecasts themselves are left out, since
    the page of a public repository is public while the question is still open.
    """
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if not path:
        return
    from forecasting_tools import ForecastReport

    mode = "published" if will_publish else "dry run"
    lines = [f"### Forecast run: {run_mode}, {mode}", ""]
    lines += [f"> {note}" for note in notes]
    if notes:
        lines.append("")
    if not forecast_reports:
        lines.append("No open question was waiting for a forecast.")
    else:
        lines += ["| Question | Result | Models |", "| --- | --- | --- |"]
        for report in forecast_reports:
            if isinstance(report, ForecastReport):
                models = sorted(
                    set(re.findall(r"\(Model: ([^)]+)\)", report.explanation or ""))
                )
                result = "ok"
                if report.errors:
                    result = f"ok, with {len(report.errors)} minor error(s)"
                lines.append(
                    f"| {report.question.page_url} | {result} | {', '.join(models)} |"
                )
            else:
                text = hide_values(str(report))
                message = " ".join(text.split())[:200].replace("|", "/")
                lines.append(f"| - | failed: {type(report).__name__}: {message} | |")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
