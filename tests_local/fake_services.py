"""Local stand-ins for everything the bot talks to, so a full run needs no key and
reaches no real service: the Metaculus API, Tavily, Google News and the models.

The questions are the public bot-testing-area posts, saved from the Metaculus API
on 2026-12-02 (fixtures/bot_testing_area_posts.json).
"""

import ast
import asyncio
import copy
import json
import re
import socket
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

FIXTURES = Path(__file__).parent / "fixtures"
# Two of the formats Metaculus refuses in a comment (utils/credential_detection.py).
KEY_SHAPED = re.compile(r"(?<![A-Za-z0-9\-])(?:AIza[0-9A-Za-z_\-]{35}|tvly-(?:dev-|prod-)?[A-Za-z0-9]{24,})")
SEASON_ID = 33121
NEXT_SEASON_ID = 39999


def _iso(days_from_now: float) -> str:
    moment = datetime.now(timezone.utc) + timedelta(days=days_from_now)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


class FakeServices:
    """One HTTP server on 127.0.0.1 that plays Metaculus, Tavily and Google News."""

    def __init__(self) -> None:
        raw = (FIXTURES / "bot_testing_area_posts.json").read_text(encoding="utf-8")
        self.posts: list[dict] = json.loads(raw)["results"]
        self.requests: list[tuple[str, str, object]] = []
        self.unexpected: list[str] = []
        self.tavily_status = 200
        self.tavily_content = "Something relevant happened. " * 5
        self.account = {"id": 999, "username": "test-bot", "is_bot": True, "is_primary_bot": True}
        self.account_status = 200
        self.extra_tournaments: list[dict] = []
        self.forecast_status = 201
        self._server: ThreadingHTTPServer | None = None

    # ---- what each tournament holds -------------------------------------------------
    def posts_for(self, tournament: str) -> list[dict]:
        if tournament == "bot-testing-area":
            return self.posts
        if tournament == str(SEASON_ID):
            # Two questions, and the bot already answered the second one.
            answered = copy.deepcopy(self.posts[1])
            answered["question"]["my_forecasts"] = {"history": [{"start_time": 1.0}]}
            return [self.posts[0], answered]
        if tournament == "minibench":
            return [self.posts[2]]
        return []

    def tournaments(self) -> list[dict]:
        def project(pid: int, slug: str, start: float, end: float, kind: str = "tournament") -> dict:
            return {
                "id": pid,
                "slug": slug,
                "type": kind,
                "start_date": _iso(start),
                "forecasting_end_date": _iso(end),
                "close_date": _iso(end + 60),
            }

        return [
            project(32916, "spring-aib-2026", -330, -210),
            project(SEASON_ID, "fall-futureeval-2026", -65, 35),
            project(NEXT_SEASON_ID, "spring-futureeval-2027", 34, 150),
            project(33300, "metaculus-cup-fall-2026", -65, 35),
            project(33301, "fall-futureeval-2026-practice", -65, 35, kind="question_series"),
        ] + self.extra_tournaments

    # ---- server ---------------------------------------------------------------------
    def start(self) -> str:
        services = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # keep the test output clean
                pass

            def _send(self, status: int, payload: object, content_type: str = "application/json") -> None:
                body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                url = urlparse(self.path)
                params = parse_qs(url.query)
                services.requests.append(("GET", url.path, params))
                if url.path == "/api/posts/":
                    wanted = params.get("tournaments", [""])[0]
                    first_page = params.get("offset", ["0"])[0] == "0"
                    results = services.posts_for(wanted) if first_page else []
                    self._send(200, {"results": results, "next": None, "previous": None})
                elif url.path == "/api/projects/tournaments/":
                    self._send(200, services.tournaments())
                elif url.path == "/api/users/me/":
                    self._send(services.account_status, services.account)
                elif url.path == "/gnews":
                    rss = (
                        '<?xml version="1.0"?><rss><channel>'
                        "<item><title>Headline one - Example Times</title>"
                        "<pubDate>Tue, 01 Dec 2026 10:00:00 GMT</pubDate></item>"
                        "<item><title>Headline two - Example Post</title>"
                        "<pubDate>Mon, 30 Nov 2026 08:00:00 GMT</pubDate></item>"
                        "</channel></rss>"
                    )
                    self._send(200, rss.encode(), "application/rss+xml")
                else:
                    services.unexpected.append(f"GET {self.path}")
                    self._send(404, {"detail": "not found"})

            def do_POST(self) -> None:
                url = urlparse(self.path)
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"null")
                services.requests.append(("POST", url.path, body))
                if url.path == "/api/questions/forecast/":
                    self._send(services.forecast_status, [])
                elif url.path == "/api/comments/create/":
                    text = (body.get("text") or "").replace("\_", "_").replace("\-", "-")
                    if KEY_SHAPED.search(text):  # as Metaculus does since 13-nov-2026
                        self._send(400, {"text": ["CREDENTIAL_DETECTED"]})
                    else:
                        self._send(201, {"id": 1})
                elif url.path == "/tavily/search":
                    if services.tavily_status != 200:
                        self._send(services.tavily_status, {"detail": {"error": "usage limit"}})
                        return
                    news = body.get("topic") == "news"
                    self._send(
                        200,
                        {
                            "query": body.get("query"),
                            "results": [
                                {
                                    "title": "A dated article" if news else "A reference page",
                                    "url": "https://example.org/a",
                                    "content": services.tavily_content,
                                    "score": 0.9,
                                    "published_date": "Tue, 01 Dec 2026 17:00:00 GMT" if news else None,
                                }
                            ],
                        },
                    )
                elif url.path == "/tavily/extract":
                    if services.tavily_status != 200:
                        self._send(services.tavily_status, {"detail": {"error": "usage limit"}})
                        return
                    self._send(
                        200,
                        {
                            "results": [
                                {"url": link, "raw_content": "The latest published value is 42. [...] Updated today."}
                                for link in body.get("urls", [])
                            ],
                            "failed_results": [],
                        },
                    )
                else:
                    services.unexpected.append(f"POST {self.path}")
                    self._send(404, {"detail": "not found"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()

    # ---- what the bot sent ----------------------------------------------------------
    def posted(self, path: str) -> list:
        return [body for method, where, body in self.requests if method == "POST" and where == path]


def block_the_internet() -> list[str]:
    """Makes any connection that leaves this machine fail, and records the attempt.
    On Windows it also switches asyncio to the selector loop: the default Proactor
    loop connects without socket.connect, so async requests would slip past."""
    import sys

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    attempts: list[str] = []
    real_connect = socket.socket.connect

    def guarded_connect(self, address):
        host = address[0] if isinstance(address, tuple) else str(address)
        if host not in ("127.0.0.1", "localhost", "::1"):
            attempts.append(str(address))
            raise OSError(f"The test tried to reach {address}")
        return real_connect(self, address)

    socket.socket.connect = guarded_connect
    return attempts


# ------------------------------------------------------------------ fake models

_NUMBER = r"-?\d+(?:\.\d+)?"


def _between_markers(prompt: str) -> str:
    start = prompt.index("START TEXT")
    return prompt[start : prompt.index("END TEXT", start)]


def fake_forecast(prompt: str) -> str:
    """Answers a forecasting prompt in the format that the prompt asks for."""
    preface = "(a) Some time is left.\n(b) Nothing changes.\n(c) A scenario.\n\n"
    if '"Probability: ZZ%"' in prompt:
        return preface + "Probability: 37%"
    if "Option_A: Probability_A" in prompt:
        options = ast.literal_eval(re.search(r"The options are: (\[.*?\])\n", prompt).group(1))
        weights = [len(options) - index for index in range(len(options))]
        shares = [round(weight / sum(weights), 4) for weight in weights]
        shares[0] = round(shares[0] + 1 - sum(shares), 4)
        return preface + "\n".join(f"{name}: {share}" for name, share in zip(options, shares))
    if "Percentile 10: YYYY-MM-DD" in prompt:
        low = datetime.fromisoformat(re.search(r"lower than (\d{4}-\d{2}-\d{2})", prompt).group(1))
        high = datetime.fromisoformat(re.search(r"higher than (\d{4}-\d{2}-\d{2})", prompt).group(1))
        span = (high - low).days
        points = [(10, 0.2), (20, 0.3), (40, 0.45), (60, 0.55), (80, 0.7), (90, 0.8)]
        return preface + "\n".join(
            f"Percentile {p}: {(low + timedelta(days=int(span * f))).date().isoformat()}" for p, f in points
        )
    if "Percentile 10: XX" in prompt:
        low = float(re.search(rf"lower than ({_NUMBER})", prompt).group(1))
        high = float(re.search(rf"higher than ({_NUMBER})", prompt).group(1))
        points = [(10, 0.2), (20, 0.3), (40, 0.45), (60, 0.55), (80, 0.7), (90, 0.8)]
        return preface + "\n".join(f"Percentile {p}: {low + (high - low) * f:.4f}" for p, f in points)
    raise AssertionError("fake_forecast does not know this prompt:\n" + prompt[:400])


def fake_parse(prompt: str) -> str:
    """Plays the parser model: turns the forecaster's text into the JSON asked for."""
    asked = prompt.split("python parsable type:", 1)[1].split("General instructions", 1)[0]
    text = _between_markers(prompt)
    if "BinaryPrediction" in asked:
        percent = re.findall(rf"Probability: ({_NUMBER})%", text)[-1]
        return json.dumps({"prediction_in_decimal": float(percent) / 100})
    if "PredictedOptionList" in asked:
        pairs = re.findall(rf"^(.+?): ({_NUMBER})$", text, flags=re.M)
        return json.dumps(
            {"predicted_options": [{"option_name": name, "probability": float(share)} for name, share in pairs]}
        )
    if "DatePercentile" in asked:
        pairs = re.findall(r"Percentile (\d+): (\d{4}-\d{2}-\d{2})", text)
        return json.dumps([{"percentile": int(p) / 100, "value": f"{day}T00:00:00Z"} for p, day in pairs])
    if "Percentile" in asked:
        pairs = re.findall(rf"Percentile (\d+): ({_NUMBER})", text)
        return json.dumps([{"percentile": int(p) / 100, "value": float(value)} for p, value in pairs])
    raise AssertionError("fake_parse does not know this type:\n" + asked)


FAILURES = {
    "429": "429 RESOURCE_EXHAUSTED: quota exceeded for {model}",
    "timeout": "litellm.Timeout: Connection timed out after 180.0 seconds ({model})",
    "503": "503 UNAVAILABLE: the model {model} is overloaded",
    "400": "400 INVALID_ARGUMENT: the request to {model} is not valid",
}


def install_fake_models(
    fail_models: set[str] | None = None,
    failure: str = "429",
    latency: float = 0.02,
    rewrite=None,
) -> list[tuple[str, str]]:
    """Replaces the one method where forecasting-tools calls a provider. Returns the
    list that fills with (model, 'forecast' | 'parse') as the bot makes its calls.

    Every call takes `latency` seconds, like a real one, so that concurrent
    predictions queue behind each other. `rewrite(kind, prompt, answer)` can change an
    answer to play a model or a parser that gets one prediction wrong."""
    from forecasting_tools import GeneralLlm
    from forecasting_tools.ai_models.ai_utils.response_types import TextTokenCostResponse

    calls: list[tuple[str, str]] = []
    fail_models = fail_models or set()

    async def direct_call(self, prompt) -> TextTokenCostResponse:
        text = prompt if isinstance(prompt, str) else json.dumps(prompt)
        parsing = "convert text into structured data" in text
        kind = "parse" if parsing else "forecast"
        calls.append((self.model, kind))
        await asyncio.sleep(latency)
        if self.model in fail_models:
            raise RuntimeError(FAILURES[failure].format(model=self.model))
        answer = fake_parse(text) if parsing else fake_forecast(text)
        if rewrite is not None:
            answer = rewrite(kind, text, answer)
        return TextTokenCostResponse(
            data=answer,
            prompt_tokens_used=10,
            completion_tokens_used=10,
            total_tokens_used=20,
            model=self.model,
            cost=0,
        )

    GeneralLlm._mockable_direct_call_to_model = direct_call
    return calls
