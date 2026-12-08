"""Checks every service the bot depends on, from the machine that runs it.

Without keys it only tells whether each service can be reached from here. With the
keys set it also sends one tiny request per model the bot uses (the forecasters of
FORECAST_MODELS or the defaults in main.py, and the parsers) and reports the
answer, which shows a wrong key, a retired model or an exhausted quota before a
tournament question does. It never prints a key and it publishes nothing.

Run by .github/workflows/probe_providers.yaml. Standard library only.
"""

import ast
import json
import os
import time
import urllib.error
import urllib.request

PROMPT = "Reply with the single word OK."
KEYS = ("METACULUS_TOKEN", "GEMINI_API_KEY", "TAVILY_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY")
ENDPOINTS = {
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}
failures = 0
secrets: list[str] = []


def usable_key(name: str) -> str | None:
    """The key, or None if it is not set or cannot be used. A key stored with a
    space or an invisible character would make the request fail in a way that
    prints it, so it is refused here, without showing it."""
    value = os.getenv(name) or ""
    if not value:
        return None
    if not value.isascii() or any(char.isspace() for char in value):
        report(False, name, 0, "has a space or an invisible character: store it again")
        return None
    secrets.append(value)
    return value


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
    except urllib.error.URLError as error:  # DNS, refused connections, timeouts
        return 0, f"URLError: {type(error.reason).__name__}"
    except Exception as error:  # never the message: it can quote a header
        return 0, type(error).__name__
    finally:
        time.sleep(1)


def report(ok: bool, label: str, status: int, text: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    detail = " ".join(text.split())
    for secret in secrets:
        detail = detail.replace(secret, "***")
    detail = detail[:220]
    print(f"{'OK  ' if ok else 'FAIL'} {label} | HTTP {status}" + (f" | {detail}" if detail else ""))


def models_used() -> list[str]:
    """The forecasters (FORECAST_MODELS, or DEFAULT_FORECAST_MODELS of main.py) and
    the parsers (PARSER_MODELS), read from main.py without importing it."""
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "main.py"), encoding="utf-8") as handle:
        tree = ast.parse(handle.read())
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("DEFAULT_FORECAST_MODELS", "PARSER_MODELS"):
                values[node.targets[0].id] = ast.literal_eval(node.value)
    roster = os.getenv("FORECAST_MODELS") or values["DEFAULT_FORECAST_MODELS"]
    names = [name.strip() for name in roster.split(",") if name.strip()]
    names += [name for name, _ in values["PARSER_MODELS"]]
    return list(dict.fromkeys(names))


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
    label = f"account '{user.get('username')}' (is_bot={user.get('is_bot')}, is_primary_bot={user.get('is_primary_bot')})"
    if user.get("is_bot") is False:
        report(False, label, status, "this is a personal account: use the bot's token")
    elif user.get("is_primary_bot") is False:
        report(False, label, status, "not the owner's primary bot: Metaculus leaves it out of leaderboards and prizes")
    else:
        report(True, label, status)


def probe_model(name: str, keys: dict[str, str | None]) -> None:
    provider, _, model = name.partition("/")
    if provider == "gemini":
        if not keys["GEMINI_API_KEY"]:
            return
        status, text = call(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            {"x-goog-api-key": keys["GEMINI_API_KEY"]},
            {"contents": [{"parts": [{"text": PROMPT}]}]},
        )
        report(status == 200, name, status, "" if status == 200 else text)
    elif provider in ENDPOINTS:
        key = keys[f"{provider.upper()}_API_KEY"]
        if not key:
            return
        status, text = call(
            ENDPOINTS[provider],
            {"Authorization": f"Bearer {key}"},
            {"model": model, "messages": [{"role": "user", "content": PROMPT}], "max_tokens": 200},
        )
        ok = status == 200 and '"choices"' in text
        report(ok, name, status, "" if ok else text)
    else:
        print(f"     not probed (no probe for this provider): {name}")


def tavily(key: str) -> None:
    print("== Tavily credits")
    status, text = call("https://api.tavily.com/usage", {"Authorization": f"Bearer {key}"})
    if status != 200:
        report(False, "usage", status, text)
        return
    try:
        data = json.loads(text)
        key_part, account = data.get("key") or {}, data.get("account") or {}
        used, limit = key_part.get("usage"), key_part.get("limit")
        plan_used, plan_limit = account.get("plan_usage"), account.get("plan_limit")
        paygo_used, paygo_limit = account.get("paygo_usage") or 0, account.get("paygo_limit") or 0
    except (ValueError, AttributeError):
        report(True, "usage", status, text)
        return
    key_out = limit is not None and used is not None and used >= limit
    plan_out = (
        plan_limit is not None and plan_used is not None and plan_used >= plan_limit
        and paygo_used >= paygo_limit
    )
    detail = f"plan: used {plan_used} of {plan_limit}" + (f"; key: used {used} of {limit}" if limit is not None else "")
    if key_out or plan_out:
        report(False, "credits", status, detail + ": out of credits, the bot falls back to Google News headlines")
    else:
        report(True, "credits", status, detail)


def main() -> int:
    keys = {name: usable_key(name) for name in KEYS}
    reachable()
    if keys["METACULUS_TOKEN"]:
        metaculus(keys["METACULUS_TOKEN"])
    if any(keys[name] for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY")):
        print("== Models the bot uses")
        for name in models_used():
            probe_model(name, keys)
    if keys["TAVILY_API_KEY"]:
        tavily(keys["TAVILY_API_KEY"])
    missing = [name for name in ("METACULUS_TOKEN", "GEMINI_API_KEY", "TAVILY_API_KEY") if not os.getenv(name)]
    if missing:
        print("== Not set yet: " + ", ".join(missing))
    print(f"== {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
