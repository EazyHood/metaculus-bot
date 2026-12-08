import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import time
import unicodedata
import xml.etree.ElementTree as ElementTree
from datetime import datetime, timezone
from typing import Literal

import dotenv
import httpx

# Runtime helpers (env validation, banners, dependency-warning suppression).
from bot_helpers import (
    check_environment,
    hide_values,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
    write_job_summary,
)

silence_noisy_dependencies()

from forecasting_tools import (
    BinaryQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    DateQuestion,
    DatePercentile,
    Percentile,
    ConditionalQuestion,
    ConditionalPrediction,
    PredictionTypes,
    PredictionAffirmed,
    BinaryPrediction,
    PredictedOption,
    PredictedOptionList,
    ReasonedPrediction,
    clean_indents,
    structure_output,
)

dotenv.load_dotenv()
logger = logging.getLogger(__name__)


################################ WHO FORECASTS ################################
# Each prediction of a question comes from the next "member", a fallback chain of
# models, and the template aggregates them: the median for binary and numeric
# questions, the mean for multiple choice.
#
# Only Gemini models forecast. On the Fall 2026 leaderboard of 2026-12-02 (81 scored
# questions, 788 bots), Metaculus's own same-prompt bots scored, per question:
# Gemini 3.8 Flash -3.1, Nemotron 3 Ultra -12.6, GPT-OSS 120B -16.4, and the bot that
# always answers the uniform distribution -17.3. A missed question scores 0, so a
# forecast from the last two costs more than no forecast. Groq and OpenRouter keys
# parse answers, and forecast only when ALLOW_WEAK_FORECASTERS=true.
#
# FORECAST_MODELS (comma separated litellm names) replaces the roster without a code
# change. The first two take turns as primary and the rest are fallbacks.
DEFAULT_FORECAST_MODELS = (
    "gemini/gemini-4-hydrogen,gemini/gemini-3.8-flash,gemini/gemini-3.6-flash"
)
WEAK_FORECAST_MODELS = {
    "GROQ_API_KEY": "groq/openai/gpt-oss-120b",
    "OPENROUTER_API_KEY": "openrouter/openrouter/free",
}

# Turning an answer into numbers is easy work: it goes to small models, so it never
# spends the forecasters' quota. Each entry is (model, key that it needs).
PARSER_MODELS = [
    ("gemini/gemini-3.5-flash-lite", "GEMINI_API_KEY"),
    ("groq/openai/gpt-oss-20b", "GROQ_API_KEY"),
    ("gemini/gemini-3.1-flash-lite", "GEMINI_API_KEY"),
    ("openrouter/openrouter/free", "OPENROUTER_API_KEY"),
]

_KEY_FOR_PROVIDER = {
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}

# Minimum seconds between two calls to one model. Free tiers count requests and
# tokens per minute for each model, and Groq allows 8K tokens a minute.
_MIN_SECONDS_BETWEEN_CALLS = {"gemini": 13.0, "groq": 21.0, "openrouter": 4.0}
_MIN_SECONDS_BY_MODEL = {"groq/openai/gpt-oss-120b": 62.0}
# After this many rate limits, timeouts or "overloaded" answers in a row, a model
# rests until the run ends: the next model of the chain answers instead.
_STRIKES_TO_REST = 2
_STRIKE_MARKS = (
    "429", "ratelimit", "rate limit", "rate_limit", "resource_exhausted", "quota",
    "timeout", "timed out", "503", "overloaded", "unavailable", "internalservererror",
    "apiconnectionerror", "connection error", "connecterror", "server disconnected",
    "remoteprotocolerror",
)

_MAX_RESEARCH_CHARS = 20000
# A link, with the two things Metaculus does to links in markdown: characters escaped
# with a backslash (`\(`, `\_`) and parentheses inside the path (`.../Mercury_(planet)`).
_URL = re.compile(r"https?://(?:\\.|\([^\s<>\"'()]*\)|[^\s<>\"'()\]\\])+")
_ESCAPED = re.compile(r"\\(.)")

# Metaculus refuses a comment that contains something shaped like an API key
# (utils/credential_detection.py in Metaculus/metaculus), and the comment carries the
# research. A page quoted in the research could hold such a string, so it is redacted.
_CREDENTIAL = re.compile(
    r"(?<![A-Za-z0-9\-])(?:"
    r"sk-or-v1-[0-9a-f]{64}"
    r"|sk-ant-[a-z]+\d{2}-[A-Za-z0-9_\-]{80,}"
    r"|sk-(?:proj|svcacct|admin)-[A-Za-z0-9_\-]{40,}"
    r"|sk-[A-Za-z0-9]{20}T3BlbkFJ[A-Za-z0-9]{20}"
    r"|sk-[0-9a-f]{32}(?![A-Za-z0-9\-])"
    r"|pplx-[A-Za-z0-9]{40,}"
    r"|AIza[0-9A-Za-z_\-]{35}"
    r"|xai-[A-Za-z0-9]{70,}"
    r"|gsk_[A-Za-z0-9]{48,}"
    r"|hf_[A-Za-z0-9]{30,}"
    r"|tvly-(?:dev-|prod-)?[A-Za-z0-9]{24,}"
    r"|fc-[0-9a-f]{32}"
    r"|e2b_[0-9a-f]{40}"
    r"|gh[pousr]_[A-Za-z0-9]{36,}"
    r"|github_pat_[A-Za-z0-9_]{80,}"
    r"|xox[abeprs]-\d+-[A-Za-z0-9\-]{20,}"
    r"|xapp-\d-[A-Za-z0-9\-]{20,}"
    r"|pypi-AgEIcHlwaS5vcmc[A-Za-z0-9_\-]{50,}"
    r")"
)
_HEADLINE_STOPWORDS = frozenset(
    "a an and any are as at be been before between by for from has have how in is it "
    "its many much of on or than that the their there these this to was were what when "
    "which who will with would".split()
)


def _llm(model: str) -> GeneralLlm:
    provider = model.split("/", 1)[0]
    if provider == "gemini":
        # litellm advises temperature 1 for Gemini 3 and newer: lower values can loop.
        return GeneralLlm(model=model, temperature=1, timeout=180, allowed_tries=2)
    if provider == "groq":
        return GeneralLlm(
            model=model,
            temperature=1,
            timeout=120,
            allowed_tries=2,
            max_tokens=4000,
            reasoning_effort="low",
        )
    return GeneralLlm(model=model, temperature=0.3, timeout=180, allowed_tries=2)


def _has_key(model: str) -> bool:
    key = _KEY_FOR_PROVIDER.get(model.split("/", 1)[0])
    return key is None or bool(os.getenv(key))


def _is_strike(error: BaseException) -> bool:
    """A failure that says the model is out of quota, slow or overloaded right now,
    rather than a problem with this one prompt."""
    text = f"{type(error).__name__} {error}".lower()
    return any(mark in text for mark in _STRIKE_MARKS)


def _redact_credentials(text: str) -> str:
    text = text.replace("\\_", "_").replace("\\-", "-")
    return _CREDENTIAL.sub("[redacted]", text)


class ModelResting(Exception):
    """The model failed too often in this run; the chain moves on without calling it."""


class CallGate:
    """Spaces the calls to each model and rests a model that keeps failing with
    rate limits, timeouts or overload."""

    def __init__(self) -> None:
        self._locks: dict[tuple[int, str], asyncio.Lock] = {}
        self._last_call: dict[str, float] = {}
        self._strikes: dict[str, int] = {}

    def is_resting(self, model: str) -> bool:
        return self._strikes.get(model, 0) >= _STRIKES_TO_REST

    def record(self, model: str, error: BaseException | None) -> None:
        if error is None:
            self._strikes[model] = 0
        elif _is_strike(error):
            self._strikes[model] = self._strikes.get(model, 0) + 1

    async def call(
        self, llm: GeneralLlm, prompt: str, system_prompt: str | None = None
    ) -> str:
        provider = llm.model.split("/", 1)[0]
        gap = _MIN_SECONDS_BY_MODEL.get(
            llm.model, _MIN_SECONDS_BETWEEN_CALLS.get(provider, 2.0)
        )
        key = (id(asyncio.get_running_loop()), llm.model)
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            # Checked again here: the predictions that queued behind a failing call
            # must not each pay for their own failure.
            if self.is_resting(llm.model):
                raise ModelResting(llm.model)
            wait = self._last_call.get(llm.model, float("-inf")) + gap - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            try:
                return await llm.invoke(prompt, system_prompt)
            finally:
                self._last_call[llm.model] = time.monotonic()


class ChainLlm(GeneralLlm):
    """A GeneralLlm that walks a fallback chain: the first model that answers wins."""

    def __init__(self, chain: list[GeneralLlm], gate: CallGate) -> None:
        super().__init__(model=chain[0].model, allowed_tries=1)
        self.chain = chain
        self.gate = gate

    async def invoke(self, prompt, system_prompt: str | None = None) -> str:
        text, _ = await self.invoke_and_name_model(prompt, system_prompt)
        return text

    async def invoke_and_name_model(
        self, prompt, system_prompt: str | None = None
    ) -> tuple[str, str]:
        errors = []
        for llm in self.chain:
            if self.gate.is_resting(llm.model):
                errors.append(f"{llm.model}: resting after repeated failures")
                continue
            try:
                text = await self.gate.call(llm, prompt, system_prompt)
            except ModelResting:
                errors.append(f"{llm.model}: resting after repeated failures")
                continue
            except Exception as error:
                self.gate.record(llm.model, error)
                errors.append(f"{llm.model}: {error!r}"[:300])
                logger.warning(f"Model failed, trying the next one: {errors[-1]}")
                continue
            self.gate.record(llm.model, None)
            return text, llm.model
        raise RuntimeError("Every model in the chain failed: " + " | ".join(errors))

    def to_dict(self) -> dict:
        return {"chain": [llm.model for llm in self.chain]}


def build_forecasters(gate: CallGate) -> list[ChainLlm]:
    roster = os.getenv("FORECAST_MODELS") or DEFAULT_FORECAST_MODELS
    usable = [name.strip() for name in roster.split(",") if name.strip()]
    usable = [name for name in usable if _has_key(name)]
    if os.getenv("ALLOW_WEAK_FORECASTERS", "").lower() == "true":
        usable += [
            name
            for key, name in WEAK_FORECAST_MODELS.items()
            if os.getenv(key) and name not in usable
        ]
    primaries, fallbacks = usable[:2], usable[2:]
    return [
        ChainLlm(
            [_llm(name) for name in primaries[turn:] + primaries[:turn] + fallbacks],
            gate,
        )
        for turn in range(len(primaries))
    ]


def build_parser(gate: CallGate) -> ChainLlm | None:
    chain = [_llm(name) for name, key in PARSER_MODELS if os.getenv(key)]
    return ChainLlm(chain, gate) if chain else None


def _source_urls(question: MetaculusQuestion) -> list[str]:
    """Links the question itself names, resolution criteria first: often the page
    that will decide the answer."""
    urls: list[str] = []
    for text in (
        question.resolution_criteria,
        question.fine_print,
        question.background_info,
    ):
        for url in _URL.findall(text or ""):
            url = _ESCAPED.sub(r"\1", url).rstrip(".,;:!?*_")
            if "metaculus.com" not in url and url not in urls:
                urls.append(url)
    return urls[:3]


def _headline_query(text: str) -> str:
    """Google News answers short keyword queries, not whole questions."""
    words = re.findall(r"[^\W_][\w'.\-]*", text)
    kept = [word for word in words if word.lower() not in _HEADLINE_STOPWORDS]
    return " ".join(kept[:9])


def _option_key(name: str) -> str:
    """An option name with the differences a parser introduces taken out: case,
    spacing, typographic quotes and dashes, and a "≥" written as ">="."""
    name = unicodedata.normalize("NFKC", name).casefold()
    for typographic, plain in (
        ("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'),
        ("\u2013", "-"), ("\u2014", "-"), ("\u2212", "-"),
        ("\u2265", ">="), ("\u2264", "<="),
    ):
        name = name.replace(typographic, plain)
    name = re.sub(r"^option\s*[_:]?\s*", "", name)
    return re.sub(r"\s+", "", name).strip(".:()")


def _match_options(predicted: PredictedOptionList, options: list[str]) -> PredictedOptionList:
    """Puts the question's exact option names on a parsed answer. Tries the exact
    name, then the name without spelling differences, then a letter: the template's
    prompt asks for "Option_A: Probability_A", so a literal answer comes back as A, B,
    C in the order of the options. Raises when an answer names something that is not
    an option or names one option twice, so that one bad prediction fails alone
    instead of the whole question."""
    by_key = {_option_key(option): option for option in options}
    if len(by_key) != len(options):
        return predicted  # options that only differ in spelling: leave them as parsed
    letters = {}
    if len(options) <= 26 and not any(len(key) == 1 and key.isalpha() for key in by_key):
        letters = {chr(ord("a") + index): option for index, option in enumerate(options)}
    matched: dict[str, float] = {}
    for item in predicted.predicted_options:
        key = _option_key(item.option_name)
        option = (
            item.option_name if item.option_name in options
            else by_key.get(key) or letters.get(key)
        )
        if option is None:
            raise ValueError(f"{item.option_name!r} is not one of the options {options}")
        if option in matched:
            raise ValueError(f"The answer gives {option!r} twice")
        matched[option] = item.probability
    # The parser is told to keep 0% options; one it dropped anyway had nothing on it.
    return PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name=option, probability=matched.get(option, 0.0))
            for option in options
        ]
    )


def _repair_distribution(value: NumericDistribution, question) -> NumericDistribution:
    """Returns a distribution the library can turn into a CDF. Percentiles that repeat
    (often two pinned to the open lower bound) break forecasting-tools 0.3.7, so they
    are spread by a millionth of the range; the answer is otherwise unchanged."""
    try:
        value.get_cdf()
        return value
    except Exception:
        pass
    step = 1e-6 * (value.upper_bound - value.lower_bound)
    values = [percentile.value for percentile in value.declared_percentiles]
    for index in range(1, len(values)):
        values[index] = max(values[index], values[index - 1] + step)
    repaired = NumericDistribution.from_question(
        [
            Percentile(percentile=percentile.percentile, value=new_value)
            for percentile, new_value in zip(value.declared_percentiles, values)
        ],
        question,
    )
    repaired.get_cdf()  # if this still fails, the prediction fails alone
    return repaired


class FallTemplateBot2026(ForecastBot):
    """
    This is the template bot for the Fall 2026 FutureEval Bot Tournament.
    This is a copy of what is used by Metaculus to run the Metac Bots in our benchmark, provided as a template for new bot makers.
    This template is given as-is, and is use-at-your-own-risk.
    We have covered most test cases in forecasting-tools it may be worth double checking key components locally.
    So far our track record has been 1 mentionable bug per season (affecting forecasts for 1-2% of total questions)

    This bot is identical to SummerTemplateBot2026.

    The main entry point of this bot is `bot.forecast_on_tournament(tournament_id)` in the parent class.
    See the script at the bottom of the file for more details on how to run the bot.
    Ignoring the finer details, the general flow is:
    - Load questions from Metaculus
    - For each question
        - Execute run_research a number of times equal to research_reports_per_question
        - Execute respective run_forecast function `predictions_per_research_report * research_reports_per_question` times
        - Aggregate the predictions
        - Submit prediction (if publish_reports_to_metaculus is True)
    - Return a list of ForecastReport objects

    Alternatively, you can use the MetaculusClient to make a custom filter of questions to forecast on
    and forecast them with `bot.forecast_questions(questions)`

    Only the research and forecast functions need to be implemented in ForecastBot subclasses,
    though you may want to override other ForecastBot functions.
    In this example, you can change the prompts to be whatever you want since,
    structure_output uses an LLM to intelligently reformat the output into the needed structure.

    By default (i.e. 'tournament' mode), when you run this script, it will forecast on any open questions in the
    primary bot tournament and MiniBench. If you want to forecast on only one or the other, you can remove one
    of them from the 'tournament' mode code at the bottom of the file.

    You can experiment with what models work best with your bot by using the `llms` parameter when initializing the bot.
    You can initialize the bot with any number of models. For example,
    ```python
    my_bot = MyBot(
        ...
        llms={  # choose your model names or GeneralLlm llms here, otherwise defaults will be chosen for you
            "default": GeneralLlm(
                model="openrouter/openai/gpt-4o", # "anthropic/claude-sonnet-4-20250514", etc (see docs for litellm)
                temperature=0.3,
                timeout=40,
                allowed_tries=2,
            ),
            "summarizer": "openai/gpt-4o-mini",
            "researcher": "asknews/news-summaries",
            "parser": "openai/gpt-4o-mini",
        },
    )
    ```

    Then you can access the model in custom functions like this:
    ```python
    research_strategy = self.get_llm("researcher", "model_name")
    if research_strategy == "asknews/news-summaries":
        ...
    # OR
    summarizer = await self.get_llm("summarizer", "llm").invoke(prompt)
    # OR
    reasoning = await self.get_llm("default", "llm").invoke(prompt)
    ```

    If you end up having trouble with rate limits and want to try a more sophisticated rate limiter try:
    ```python
    from forecasting_tools import RefreshingBucketRateLimiter
    rate_limiter = RefreshingBucketRateLimiter(
        capacity=2,
        refresh_rate=1,
    ) # Allows 1 request per second on average with a burst of 2 requests initially. Set this as a class variable
    await self.rate_limiter.wait_till_able_to_acquire_resources(1) # 1 because it's consuming 1 request (use more if you are adding a token limit)
    ```
    Additionally OpenRouter has large rate limits immediately on account creation
    """

    # One parsing sample: a second one doubled the calls for little gain.
    _structure_output_validation_samples = 1

    # Set in main(): the forecasting members, in the order they take turns.
    _members: list[ChainLlm] = []
    _member_calls: dict[str, int] = {}
    _research_cache: dict[str, str] = {}

    ##################################### ENSEMBLE #####################################

    async def _make_prediction(self, question, research):
        """Checks each prediction on its own, so that one bad answer out of three fails
        alone instead of breaking the aggregation of the whole question."""
        prediction = await super()._make_prediction(question, research)
        value = prediction.prediction_value
        if isinstance(question, MultipleChoiceQuestion) and isinstance(
            value, PredictedOptionList
        ):
            prediction.prediction_value = _match_options(value, question.options)
        elif isinstance(value, NumericDistribution):
            prediction.prediction_value = _repair_distribution(value, question)
        return prediction

    def _create_unified_explanation(self, *args, **kwargs) -> str:
        """The comment, with anything shaped like an API key removed: Metaculus
        refuses such a comment after the forecast is already published, and the bot
        would then skip the question for good."""
        return _redact_credentials(super()._create_unified_explanation(*args, **kwargs))

    def _no_forecaster_left(self) -> bool:
        return bool(self._members) and all(
            self._members[0].gate.is_resting(llm.model)
            for member in self._members
            for llm in member.chain
        )

    async def _invoke_member(self, question: MetaculusQuestion, prompt: str) -> str:
        """Ask the next member about this question. The text names the model that answered."""
        if not self._members:
            raise RuntimeError("No forecasting model is configured.")
        # Sub-questions of a group share the page, so the turn is kept per question.
        turn_key = f"{question.page_url}#{getattr(question, 'id_of_question', None)}"
        calls = self._member_calls.get(turn_key, 0)
        self._member_calls[turn_key] = calls + 1
        member = self._members[calls % len(self._members)]
        text, model = await member.invoke_and_name_model(prompt)
        return f"{text}\n\n(Model: {model})"

    ##################################### RESEARCH #####################################

    async def run_research(self, question: MetaculusQuestion) -> str:
        """News of the last month, general web results and the pages the question
        names, all from Tavily. Without Tavily, or when its news search fails, Google
        News headlines. Every step is optional: a failure leaves that section out."""
        query = (question.question_text or "")[:380]
        cache_key = _research_key(question)
        if cache_key in self._research_cache:
            return self._research_cache[cache_key]["text"]
        if self._no_forecaster_left():
            # Researching would spend Tavily credits on a question nobody can answer.
            raise RuntimeError("No forecasting model can answer in this run: research skipped.")
        sections: list[str] = []
        async with httpx.AsyncClient(timeout=40, follow_redirects=True) as client:
            if os.getenv("TAVILY_API_KEY"):
                steps = await asyncio.gather(
                    self._tavily_search(client, query, news=True),
                    self._tavily_search(client, query, news=False),
                    self._tavily_sources(client, question, query),
                    return_exceptions=True,
                )
                for step in steps:
                    if isinstance(step, BaseException):
                        logger.warning(f"Research step failed: {step!r}")
                    elif step:
                        sections.append(step)
            if not any(section.startswith("## Recent news") for section in sections):
                try:
                    sections.append(await self._google_news(client, query))
                except Exception as error:
                    logger.warning(f"Google News fallback failed: {error!r}")
        research = "\n\n".join(section for section in sections if section)
        research = _redact_credentials(research)[:_MAX_RESEARCH_CHARS]
        if research:
            self._research_cache[cache_key] = {"at": time.time(), "text": research}
            # Saved now, not at the end: a run that `timeout` stops keeps its research.
            save_research_cache(os.getenv("RESEARCH_CACHE_FILE"), self._research_cache)
        logger.info(
            f"Research for {question.page_url}: {len(research)} characters, "
            f"{sum(1 for section in sections if section)} section(s)"
        )
        return research

    async def _tavily(self, client: httpx.AsyncClient, endpoint: str, body: dict) -> dict:
        base_url = os.getenv("TAVILY_API_BASE_URL", "https://api.tavily.com").rstrip("/")
        response = await client.post(
            f"{base_url}/{endpoint}",
            headers={"Authorization": f"Bearer {os.environ['TAVILY_API_KEY']}"},
            json=body,
        )
        response.raise_for_status()
        return response.json()

    async def _tavily_search(
        self, client: httpx.AsyncClient, query: str, news: bool
    ) -> str:
        body = {
            "query": query,
            "topic": "news" if news else "general",
            "search_depth": "basic",
            "max_results": 8 if news else 5,
            "include_published_date": True,
        }
        if news:
            body["time_range"] = "month"
        results = (await self._tavily(client, "search", body)).get("results", [])
        lines = [
            f"- {item.get('published_date') or 'undated'} | {item.get('title', '')}: "
            f"{(item.get('content') or '')[:600]} ({item.get('url', '')})"
            for item in results
        ]
        if not lines:
            return ""
        title = "## Recent news (Tavily, last month)" if news else "## Web results (Tavily)"
        return title + "\n" + "\n".join(lines)

    async def _tavily_sources(
        self, client: httpx.AsyncClient, question: MetaculusQuestion, query: str
    ) -> str:
        urls = _source_urls(question)
        if not urls:
            return ""
        body = {
            "urls": urls,
            "query": query,
            "chunks_per_source": 4,
            "extract_depth": "basic",
        }
        results = (await self._tavily(client, "extract", body)).get("results", [])
        blocks = [
            f"### {item.get('url', '')}\n{(item.get('raw_content') or '')[:3000]}"
            for item in results
            if item.get("raw_content")
        ]
        if not blocks:
            return ""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return f"## Pages named in the question, as fetched on {today}\n" + "\n\n".join(
            blocks
        )

    async def _google_news(self, client: httpx.AsyncClient, query: str) -> str:
        url = os.getenv("GOOGLE_NEWS_RSS_URL", "https://news.google.com/rss/search")
        response = await client.get(
            url,
            params={"q": _headline_query(query), "hl": "en-US", "gl": "US", "ceid": "US:en"},
        )
        response.raise_for_status()
        items = ElementTree.fromstring(response.text).findall("./channel/item")[:12]
        lines = [
            f"- {item.findtext('pubDate', 'undated')} | {item.findtext('title', '')}"
            for item in items
        ]
        if not lines:
            return ""
        return "## Recent headlines (Google News, titles only)\n" + "\n".join(lines)

    ##################################### BINARY QUESTIONS #####################################

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Question background:
            {question.background_info}


            This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A brief description of a scenario that results in a No outcome.
            (d) A brief description of a scenario that results in a Yes outcome.

            You write your rationale remembering that good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time.
            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )

        return await self._binary_prompt_to_forecast(question, prompt)

    async def _binary_prompt_to_forecast(
        self,
        question: BinaryQuestion,
        prompt: str,
    ) -> ReasonedPrediction[float]:
        reasoning = await self._invoke_member(question, prompt)
        logger.debug(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a probability forecast for a binary question.
            {self._create_resolved_question_parsing_message()}
            """
        )
        binary_prediction: BinaryPrediction = await structure_output(
            reasoning,
            BinaryPrediction,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )
        decimal_pred = max(0.01, min(0.99, binary_prediction.prediction_in_decimal))

        logger.debug(
            f"Forecasted URL {question.page_url} with prediction: {decimal_pred}."
        )
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=reasoning)

    ##################################### MULTIPLE CHOICE QUESTIONS #####################################

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            The options are: {question.options}


            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A description of a scenario that results in an unexpected outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You write your rationale remembering that (1) good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time, and (2) good forecasters leave some moderate probability on most options to account for unexpected outcomes.

            The last thing you write is your final probabilities for the N options in this order {question.options} as:
            Option_A: Probability_A
            Option_B: Probability_B
            ...
            Option_N: Probability_N
            """
        )
        return await self._multiple_choice_prompt_to_forecast(question, prompt)

    async def _multiple_choice_prompt_to_forecast(
        self,
        question: MultipleChoiceQuestion,
        prompt: str,
    ) -> ReasonedPrediction[PredictedOptionList]:
        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}

            The text you are parsing may prepend these options with some variation of "Option" which you should remove if not part of the option names I just gave you.
            Additionally, you may sometimes need to parse a 0% probability. Please do not skip options with 0% but rather make it an entry in your final list with 0% probability.
            {self._create_resolved_question_parsing_message()}
            """
        )
        reasoning = await self._invoke_member(question, prompt)
        logger.debug(f"Reasoning for URL {question.page_url}: {reasoning}")
        predicted_option_list: PredictedOptionList = await structure_output(
            text_to_structure=reasoning,
            output_type=PredictedOptionList,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )

        logger.debug(
            f"Forecasted URL {question.page_url} with prediction: {predicted_option_list}."
        )
        return ReasonedPrediction(
            prediction_value=predicted_option_list, reasoning=reasoning
        )

    ##################################### NUMERIC QUESTIONS #####################################

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Units for answer: {question.unit_of_measure if question.unit_of_measure else "Not stated (please infer this)"}

            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - Please notice the units requested and give your answer in these units (e.g. whether you represent a number as 1,000,000 or 1 million).
            - Never use scientific notation.
            - Always start with a smaller number (more negative if negative) and then increase from there. The value for percentile 10 should always be less than the value for percentile 20, and so on.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer as:
            "
            Percentile 10: XX (lowest number value)
            Percentile 20: XX
            Percentile 40: XX
            Percentile 60: XX
            Percentile 80: XX
            Percentile 90: XX (highest number value)
            "
            """
        )
        return await self._numeric_prompt_to_forecast(question, prompt)

    async def _numeric_prompt_to_forecast(
        self,
        question: NumericQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self._invoke_member(question, prompt)
        logger.debug(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a numeric question.
            - This text is trying to answer the numeric question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - When parsing the text, please make sure to give the values (the ones assigned to percentiles) in terms of the correct units.
            - The units for the forecast are: {question.unit_of_measure}
            - Your work will be shown publicly with these units stated verbatim after the numbers your parse.
            - As an example, someone else guessed that the answer will be between {question.lower_bound} {question.unit_of_measure} and {question.upper_bound} {question.unit_of_measure}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - If the answer doesn't give the answer in the correct units, you should parse it in the right units. For instance if the answer gives numbers as $500,000,000 and units are "B $" then you should parse the answer as 0.5 (since $500,000,000 is $0.5 billion).
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            - Turn any values that are in scientific notation into regular numbers.
            """
        )
        percentile_list: list[Percentile] = await structure_output(
            reasoning,
            list[Percentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.debug(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    ##################################### DATE QUESTIONS #####################################

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - This is a date question, and as such, the answer must be expressed in terms of dates.
            - The dates must be written in the format of YYYY-MM-DD. If hours matter, please append the date with the hour in UTC and military time: YYYY-MM-DDTHH:MM:SSZ. No other formatting is allowed.
            - Always start with a lower date chronologically and then increase from there.
            - Do NOT forget this. The dates must be written in chronological order starting at the earliest time at percentile 10 and increasing from there.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer as:
            "
            Percentile 10: YYYY-MM-DD (oldest date)
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD (newest date)
            "
            """
        )
        forecast = await self._date_prompt_to_forecast(question, prompt)
        return forecast

    async def _date_prompt_to_forecast(
        self,
        question: DateQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self._invoke_member(question, prompt)
        logger.debug(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a date question.
            - This text is trying to answer the question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - As an example, someone else guessed that the answer will be between {question.lower_bound} and {question.upper_bound}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - The output is given as dates/times please format it into a valid datetime parsable string. Assume midnight UTC if no hour is given.
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            """
        )
        date_percentile_list: list[DatePercentile] = await structure_output(
            reasoning,
            list[DatePercentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )

        percentile_list = [
            Percentile(
                percentile=percentile.percentile,
                value=percentile.value.timestamp(),
            )
            for percentile in date_percentile_list
        ]
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.debug(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _create_resolved_question_parsing_message(self) -> str:
        return "- If the text concludes that the question has already resolved *in the past* (i.e. it treats the question as decided rather than something to forecast), please DO NOT return a parsed output, even if a final forecast is also given. Instead indicate that the answer is not explicitly given in the text.\n"

    def _create_single_distribution_parsing_message(
        self, question: NumericQuestion | DateQuestion
    ) -> str:
        message = (
            "- The text may contain multiple percentile distributions (e.g. forecasts for several related questions/entities, or intermediate drafts before a final answer). You must return exactly ONE distribution: the single final distribution that answers the question stated above.\n"
            "- Never merge or concatenate percentile lists that refer to different entities, options, or scenarios. Each percentile should appear at most once in your output.\n"
            "- If there are multiple final distributions and you cannot tell which one answers the question stated above, do not guess or combine them. Instead indicate that the answer is not explicitly given in the text."
        )
        if question.group_question_option is not None:
            message += (
                f'\n- This question is specifically about "{question.group_question_option}" (one subquestion within a group of related questions). '
                f'If the text gives distributions for multiple subjects, return only the distribution for "{question.group_question_option}".'
            )
        return message

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            if question.nominal_upper_bound is not None:
                upper_bound_number = question.nominal_upper_bound
            else:
                upper_bound_number = question.upper_bound
            if question.nominal_lower_bound is not None:
                lower_bound_number = question.nominal_lower_bound
            else:
                lower_bound_number = question.lower_bound
            unit_of_measure = question.unit_of_measure
        elif isinstance(question, DateQuestion):
            upper_bound_number = question.upper_bound.date().isoformat()
            lower_bound_number = question.lower_bound.date().isoformat()
            unit_of_measure = ""
        else:
            raise ValueError()

        if question.open_upper_bound:
            upper_bound_message = f"The question creator thinks the number is likely not higher than {upper_bound_number} {unit_of_measure}."
        else:
            upper_bound_message = f"The outcome can not be higher than {upper_bound_number} {unit_of_measure}."

        if question.open_lower_bound:
            lower_bound_message = f"The question creator thinks the number is likely not lower than {lower_bound_number} {unit_of_measure}."
        else:
            lower_bound_message = f"The outcome can not be lower than {lower_bound_number} {unit_of_measure}."
        return upper_bound_message, lower_bound_message

    ##################################### CONDITIONAL QUESTIONS #####################################

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
        """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            # TODO: add option to not affirm current parent/child forecasts, create new forecast
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast, but previous forecasting information that is relevant to your current forecast.
            The reasoning for the {question_type} Question was as such:
            ```
            {reasoning.reasoning}
            ```
            This is absolutely essential: do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(
        self, question: MetaculusQuestion
    ) -> str:
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            As you are given a conditional question with a parent and child, you are to only forecast the **CHILD** question, given the parent question's resolution.
            You never re-forecast the parent question under any circumstances, but you use probabilistic reasoning, strongly considering the parent question's resolution, to forecast the child question.
            """
        )


# Lines for the run page that are not about one question.
NOTES: list[str] = []
# The research of each question is kept between runs (the workflow saves this file in
# GitHub's cache), so a question that has to be tried again does not spend Tavily
# credits again. Questions stay open for 3 hours.
RESEARCH_CACHE_HOURS = 6


def _research_key(question: MetaculusQuestion) -> str:
    content = f"{question.question_text}|{question.resolution_criteria}|{question.fine_print}"
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
    return f"{getattr(question, 'id_of_question', None)}:{digest}"


def load_research_cache(path: str | None) -> dict:
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            entries = json.load(handle)
        oldest = time.time() - RESEARCH_CACHE_HOURS * 3600
        return {
            key: entry for key, entry in entries.items()
            if isinstance(entry, dict) and entry.get("at", 0) >= oldest and entry.get("text")
        }
    except Exception as error:
        logger.warning(f"Could not read the research cache: {error!r}")
        return {}


def save_research_cache(path: str | None, entries: dict) -> None:
    if not path:
        return
    try:
        # Written to a temporary file first: a run cut short (the workflow's
        # `timeout`, a cancelled job) never leaves a half-written cache.
        with open(f"{path}.tmp", "w", encoding="utf-8") as handle:
            json.dump(entries, handle)
        os.replace(f"{path}.tmp", path)
    except Exception as error:
        logger.warning(f"Could not save the research cache: {error!r}")


class PublicLogFilter(logging.Filter):
    """The Actions log of a public repository is public while the questions are still
    open. forecasting-tools quotes forecasts in its warnings and errors: the model's
    text between ```, pydantic's input_value=37, "Value: 1.0", Percentile(...). For its
    records only the text before the first colon is kept; every other record loses
    the quoted text and values."""

    NOTE = " [details hidden in the public log]"
    _COLON = re.compile(r":\s")

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        library = record.name.startswith("forecasting_tools")
        kept = self._COLON.split(message, 1)[0] if library else hide_values(message)
        error = record.exc_info[1] if record.exc_info else None
        if kept != message or (error is not None and library):
            record.msg = kept.rstrip() + self.NOTE
            record.args = ()
            record.exc_info = None
            record.exc_text = None
        return True

# Seconds before the first retry of a failed account check (doubled for the second).
_ACCOUNT_RETRY_SECONDS = 5

# The seasonal bot tournaments have been named like this since 2025: fall-aib-2025,
# spring-aib-2026, summer-futureeval-2026, fall-futureeval-2026.
SEASON_SLUG = re.compile(r"^(spring|summer|fall|winter)-(futureeval|aib)-20\d\d$")


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _is_season(project: dict) -> bool:
    return bool(SEASON_SLUG.match(project.get("slug") or "")) or (
        project.get("bot_leaderboard_status") == "bots_only"
    )


def season_tournaments(client: MetaculusClient) -> list[int | str]:
    """The seasonal bot tournaments that take forecasts today, read from the API so a
    new season needs no code change: a tournament counts if its slug follows the
    seasons' naming or if its leaderboard is for bots only. Falls back to the id the
    library ships with."""
    try:
        response = httpx.get(
            f"{client.base_url}/projects/tournaments/",
            headers={"Authorization": f"Token {client.token}"},
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
        projects = data.get("results", []) if isinstance(data, dict) else data
        now = datetime.now(timezone.utc)
        found: list[int | str] = []
        for project in projects:
            if project.get("type") != "tournament":
                continue
            if not _is_season(project):
                continue
            start = _parse_time(project.get("start_date"))
            end = _parse_time(
                project.get("forecasting_end_date") or project.get("close_date")
            )
            if (start is None or start <= now) and (end is None or now <= end):
                found.append(project["id"])
        if found:
            return found
        logger.warning("The API lists no seasonal tournament open today.")
        NOTES.append("The API lists no seasonal bot tournament open today: only MiniBench is checked.")
    except Exception as error:
        logger.warning(f"Could not list the tournaments: {error!r}")
    return [client.CURRENT_AI_COMPETITION_ID]


def forecasting_account(client: MetaculusClient, run_mode: str) -> str:
    """The account behind the token. Stops the run when it cannot be read, when it is
    a person's account (the bot tournaments take forecasts from bot accounts only)
    and, in tournament mode, when it is not the owner's primary bot (Metaculus leaves
    the others out of leaderboards and prizes)."""
    for attempt in range(3):
        try:
            response = httpx.get(
                f"{client.base_url}/users/me/",
                headers={"Authorization": f"Token {client.token}"},
                timeout=30,
                follow_redirects=True,
            )
            response.raise_for_status()
            user = response.json()
            break
        except Exception as error:
            logger.warning(f"Could not read the account behind the token: {error!r}")
            if attempt < 2:
                time.sleep(_ACCOUNT_RETRY_SECONDS * (attempt + 1))
    else:
        raise SystemExit(
            "❌  Could not check which account METACULUS_TOKEN belongs to, so nothing is "
            "published in this run. The next run tries again."
        )
    username = user.get("username") or str(user.get("id"))
    if user.get("is_bot") is False:
        raise SystemExit(
            f"❌  METACULUS_TOKEN belongs to the personal account '{username}'. "
            "Use the token of the bot account: "
            "https://www.metaculus.com/accounts/settings/bots/"
        )
    if run_mode == "tournament" and user.get("is_primary_bot") is False:
        raise SystemExit(
            f"❌  '{username}' is not the primary bot of its owner: Metaculus leaves it "
            "out of leaderboards and prizes. Use the token of the first bot: "
            "https://www.metaculus.com/accounts/settings/bots/"
        )
    return username


def tournaments_for(run_mode: str, client: MetaculusClient) -> list[int | str]:
    if run_mode == "metaculus_cup":
        # The Metaculus Cup may be uninitialized near the start of a season
        # (Jan/May/Sep).
        return [client.CURRENT_METACULUS_CUP_ID]
    if run_mode == "test_questions":
        # The bot-testing-area tournament has one question of every type, is not
        # scored, and is where Metaculus asks bot makers to try changes.
        return ["bot-testing-area"]
    override = [item.strip() for item in os.getenv("TOURNAMENT_IDS", "").split(",")]
    override = [item for item in override if item]
    if override:
        return [int(item) if item.isdigit() else item for item in override]
    # The slug "minibench" always points at the MiniBench round that is running.
    return [*season_tournaments(client), client.CURRENT_MINIBENCH_ID]


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    # httpx logs every URL at INFO, and a search URL can carry the question text.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if os.getenv("GITHUB_ACTIONS") == "true":
        for handler in logging.getLogger().handlers:
            if not any(isinstance(f, PublicLogFilter) for f in handler.filters):
                handler.addFilter(PublicLogFilter())
        # It warns "adjusting to 0.999" when it clamps a probability: that is a forecast.
        logging.getLogger("forecasting_tools.data_models.binary_report").setLevel(logging.ERROR)

    parser = argparse.ArgumentParser(description="Run the forecasting bot")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["tournament", "metaculus_cup", "test_questions"],
        default="tournament",
        help="What to forecast on (default: tournament)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Forecast but publish nothing to Metaculus",
    )
    args = parser.parse_args(argv)
    run_mode: Literal["tournament", "metaculus_cup", "test_questions"] = args.mode
    publish_to_metaculus = not args.dry_run
    NOTES.clear()

    check_environment(strict=True)
    print_startup_banner(run_mode, will_publish=publish_to_metaculus)

    gate = CallGate()
    members = build_forecasters(gate)
    parser_llm = build_parser(gate)
    if not members or parser_llm is None:
        print(
            "❌  No forecasting model can run with the keys that are set. "
            "GEMINI_API_KEY is the one this bot needs."
        )
        return 1
    print(
        "🧠  Forecasters: "
        + " | ".join(" → ".join(llm.model for llm in member.chain) for member in members)
        + "\n    Parser: "
        + " → ".join(llm.model for llm in parser_llm.chain)
        + "\n"
    )

    # One research pass per question and, by default, three predictions that take
    # turns between the members. The template aggregates them (median for binary
    # and numeric questions, mean for multiple choice).
    template_bot = FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=int(os.getenv("PREDICTIONS_PER_QUESTION") or 3),
        use_research_summary_to_forecast=False,
        enable_summarize_research=False,
        publish_reports_to_metaculus=publish_to_metaculus,
        folder_to_save_reports_to=None,
        # The bot tournaments ask for one forecast per question. Elsewhere a rerun
        # replaces the forecast, which is what a test wants.
        skip_previously_forecasted_questions=run_mode == "tournament",
        extra_metadata_in_explanation=True,
        llms={
            "default": members[0],
            "summarizer": parser_llm,
            "researcher": "no_research",
            "parser": parser_llm,
        },
    )
    template_bot._members = members
    template_bot._member_calls = {}
    cache_path = os.getenv("RESEARCH_CACHE_FILE")
    template_bot._research_cache = load_research_cache(cache_path)

    account = forecasting_account(template_bot.metaculus_client, run_mode)
    print(f"👤  Forecasting as: {account}")
    targets = tournaments_for(run_mode, template_bot.metaculus_client)
    print(f"🎯  Forecasting on: {', '.join(str(target) for target in targets)}\n")

    # All tournaments in one event loop: the gate's locks belong to the loop.
    async def forecast_on_all() -> list:
        reports: list = []
        for target in targets:
            try:
                reports += await template_bot.forecast_on_tournament(
                    target, return_exceptions=True
                )
            except Exception as error:
                logger.error(f"Could not forecast on {target}: {error!r}")
                reports.append(error)
        return reports

    try:
        forecast_reports = asyncio.run(forecast_on_all())
    finally:
        save_research_cache(cache_path, template_bot._research_cache)

    # The log of a public repository is public while the questions are still open,
    # so in GitHub Actions only the errors are logged in full.
    if os.getenv("GITHUB_ACTIONS") == "true":
        to_log = [report for report in forecast_reports if isinstance(report, BaseException)]
    else:
        to_log = forecast_reports
    if to_log:
        template_bot.log_report_summary(to_log, raise_errors=False)
    tournament_url = (
        f"https://www.metaculus.com/tournament/{targets[0]}/" if targets else None
    )
    print_run_summary_banner(
        forecast_reports,
        will_publish=publish_to_metaculus,
        tournament_url=tournament_url,
    )
    write_job_summary(forecast_reports, publish_to_metaculus, run_mode, NOTES)

    # A question that failed is tried again by the next run while it stays open, so
    # only a run where nothing worked is reported as failed.
    failures = [report for report in forecast_reports if isinstance(report, BaseException)]
    return 1 if failures and len(failures) == len(forecast_reports) else 0


if __name__ == "__main__":
    raise SystemExit(main())
