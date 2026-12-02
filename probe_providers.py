"""Checks every service the bot depends on, from the machine that runs it.

Without keys it only tells whether each service can be reached from here. With the
keys set it also sends one tiny request per model the bot uses and reports the
answer, which shows a wrong key, a retired model or an exhausted quota before a
tournament question does. It never prints a key and it publishes nothing.

Run by .github/workflows/probe_providers.yaml. Standard library only.
"""

import json
import os
import re
import time
import urllib.error
import urllib.request

PROMPT = "Reply with the single word OK."
failures = 0


def gemini_models() -> list[str]:
    """The Gemini models that main.py names, so this list cannot drift from the bot."""
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "main.py"), encoding="utf-8") as handle:
        source = handle.read()
    source += "," + os.getenv("FORECAST_MODELS", "")
    return list(dict.fromkeys(re.findall(r"gemini/(gemini-[0-9][\w.\-]*)", source)))


def call(url: str, headers: dict | None = None, body: dict | None = None) -> tuple[int, str]:
    data = json.dumps(body).encode() if body is not None else None
    headers = {"User-Agent": "metaculus-bot-probe", **(headers or {})}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            return response.status, response.read().decode(errors="replace")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode(errors="replace")
    except Exception as error:  # DNS, timeouts, refused connections
        return 0, repr(error)
    finally:
        time.sleep(1)


def report(ok: bool, label: str, status: int, text: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    detail = " ".join(text.split())[:220]
    print(f"{'OK  ' if ok else 'FAIL'} {label} | HTTP {status}" + (f" | {detail}" if detail else ""))


def reachable() -> None:
    """A service that answers at all, even with 'who are you?', can be reached."""
    print("== Can each service be reached from here? (no key used)")
    targets = [
        ("Metaculus API", "https://www.metaculus.com/api/projects/tournaments/minibench/", None, (200,)),
        ("Gemini API", "https://generativelanguage.googleapis.com/v1beta/models", None, (200, 400, 401, 403)),
        ("Tavily API", "https://api.tavily.com/search", {"query": "x"}, (400, 401, 403, 422)),
        ("Groq API", "https://api.groq.com/openai/v1/models", None, (200, 401)),
        ("OpenRouter API", "https://openrouter.ai/api/v1/models", None, (200,)),
        ("Google News RSS", "https://news.google.com/rss/search?q=metaculus&hl=en-US&gl=US&ceid=US:en", None, (200,)),
    ]
    for label, url, body, expected in targets:
        status, text = call(url, body=body)
        # Groq answers 403 "Access denied" to networks it blocks, such as some VPNs.
        report(status in expected, label, status, "" if status in expected else text)


def metaculus(token: str) -> None:
    print("== Metaculus token")
    status, text = call("https://www.metaculus.com/api/users/me/", {"Authorization": f"Token {token}"})
    if status != 200:
        report(False, "token", status, text)
        return
    user = json.loads(text)
    is_bot = user.get("is_bot")
    report(is_bot is not False, f"account '{user.get('username')}' (is_bot={is_bot})", status,
           "" if is_bot is not False else "this is a personal account: use the bot's token")


def gemini(key: str) -> None:
    print("== Gemini models")
    for model in gemini_models():
        status, text = call(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            {"x-goog-api-key": key},
            {"contents": [{"parts": [{"text": PROMPT}]}]},
        )
        report(status == 200, model, status, "" if status == 200 else text)


def openai_style(label: str, url: str, key: str, model: str) -> None:
    status, text = call(
        url,
        {"Authorization": f"Bearer {key}"},
        {"model": model, "messages": [{"role": "user", "content": PROMPT}], "max_tokens": 200},
    )
    report(status == 200 and '"choices"' in text, f"{label} {model}", status, "" if status == 200 else text)


def tavily(key: str) -> None:
    print("== Tavily credits")
    status, text = call("https://api.tavily.com/usage", {"Authorization": f"Bearer {key}"})
    report(status == 200, "usage", status, text)


def main() -> int:
    reachable()
    if os.getenv("METACULUS_TOKEN"):
        metaculus(os.environ["METACULUS_TOKEN"])
    if os.getenv("GEMINI_API_KEY"):
        gemini(os.environ["GEMINI_API_KEY"])
    if os.getenv("GROQ_API_KEY"):
        print("== Groq (parses answers)")
        openai_style("groq", "https://api.groq.com/openai/v1/chat/completions",
                     os.environ["GROQ_API_KEY"], "openai/gpt-oss-20b")
    if os.getenv("OPENROUTER_API_KEY"):
        print("== OpenRouter (parses answers)")
        openai_style("openrouter", "https://openrouter.ai/api/v1/chat/completions",
                     os.environ["OPENROUTER_API_KEY"], "openrouter/free")
    if os.getenv("TAVILY_API_KEY"):
        tavily(os.environ["TAVILY_API_KEY"])
    missing = [name for name in ("METACULUS_TOKEN", "GEMINI_API_KEY", "TAVILY_API_KEY") if not os.getenv(name)]
    if missing:
        print("== Not set yet: " + ", ".join(missing))
    print(f"== {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
