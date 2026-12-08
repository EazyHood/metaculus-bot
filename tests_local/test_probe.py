"""Offline checks for probe_providers.py: the network is replaced, no key is real.

Run from the repo root:  python tests_local/test_probe.py
"""

import contextlib
import io
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

for name in ("METACULUS_TOKEN", "GEMINI_API_KEY", "TAVILY_API_KEY", "GROQ_API_KEY",
             "OPENROUTER_API_KEY", "FORECAST_MODELS"):
    os.environ.pop(name, None)

import probe_providers as probe  # noqa: E402

probe.time.sleep = lambda seconds: None


def check(condition: bool, message: str) -> None:
    print(("PASS " if condition else "FAIL ") + message)
    if not condition:
        raise SystemExit(1)


class FakeNet:
    def __init__(self, account=None, usage=None, echo_key=False) -> None:
        self.account = account or {"username": "my-bot", "is_bot": True, "is_primary_bot": True}
        self.usage = usage or {"key": {"usage": 10, "limit": None},
                               "account": {"plan_usage": 10, "plan_limit": 1000}}
        self.echo_key = echo_key
        self.urls: list[str] = []

    def call(self, url, headers=None, body=None):
        self.urls.append(url)
        if "users/me" in url:
            return 200, json.dumps(self.account)
        if "tavily.com/usage" in url:
            return 200, json.dumps(self.usage)
        if ":generateContent" in url:
            if self.echo_key:
                return 400, f"API key not valid: {headers['x-goog-api-key']}"
            return 200, '{"candidates": []}'
        if "chat/completions" in url:
            return 200, '{"choices": [{"message": {"content": "OK"}}]}'
        if url.endswith("tavily.com/search"):
            return 401, '{"detail": {"error": "Unauthorized"}}'  # reachable, no key sent
        return 200, "{}"


def run(env: dict, net: FakeNet) -> tuple[int, str]:
    for name in ("METACULUS_TOKEN", "GEMINI_API_KEY", "TAVILY_API_KEY", "GROQ_API_KEY",
                 "OPENROUTER_API_KEY", "FORECAST_MODELS"):
        os.environ.pop(name, None)
    os.environ.update(env)
    probe.failures = 0
    probe.secrets.clear()
    probe.call = net.call
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = probe.main()
    return code, out.getvalue()


def test_models_used() -> None:
    names = probe.models_used()
    check(names[:3] == ["gemini/gemini-4-hydrogen", "gemini/gemini-3.8-flash", "gemini/gemini-3.6-flash"]
          and "gemini/gemini-3.5-flash-lite" in names and "groq/openai/gpt-oss-20b" in names,
          "by default the probe checks the forecasters and the parsers of main.py")
    os.environ["FORECAST_MODELS"] = "gemini/gemini-flash-latest, openrouter/google/gemini-4-carbon"
    names = probe.models_used()
    os.environ.pop("FORECAST_MODELS")
    check(names[:2] == ["gemini/gemini-flash-latest", "openrouter/google/gemini-4-carbon"]
          and "gemini/gemini-4-hydrogen" not in names,
          "with FORECAST_MODELS it checks those models instead of the defaults")


def test_full_run() -> None:
    net = FakeNet()
    code, out = run({"METACULUS_TOKEN": "tok", "GEMINI_API_KEY": "gkey", "TAVILY_API_KEY": "tvly-key"}, net)
    gemini_calls = [u for u in net.urls if ":generateContent" in u]
    check(code == 0 and "0 failure(s)" in out, "all fine: 0 failures")
    check(len(gemini_calls) == 5, f"each Gemini model the bot uses is called once ({len(gemini_calls)})")
    check("plan: used 10 of 1000" in out, "the Tavily credits are shown as numbers")


def test_problems_are_reported() -> None:
    net = FakeNet(account={"username": "bot-2", "is_bot": True, "is_primary_bot": False})
    code, out = run({"METACULUS_TOKEN": "tok"}, net)
    check(code == 1 and "not the owner's primary bot" in out, "a secondary bot's token is a failure")

    net = FakeNet(usage={"key": {"usage": 1000, "limit": None},
                         "account": {"plan_usage": 1000, "plan_limit": 1000, "paygo_usage": 0, "paygo_limit": 0}})
    code, out = run({"TAVILY_API_KEY": "tvly-key"}, net)
    check(code == 1 and "out of credits" in out, "Tavily with no credits left is a failure")

    net = FakeNet()
    code, out = run({"GEMINI_API_KEY": "﻿AIzaSECRETVALUE"}, net)
    check(code == 1 and "invisible character" in out and "SECRETVALUE" not in out
          and not [u for u in net.urls if ":generateContent" in u],
          "a key with an invisible character is refused without being used or shown")

    net = FakeNet(echo_key=True)
    code, out = run({"GEMINI_API_KEY": "AIzaSECRETVALUE"}, net)
    check(code == 1 and "SECRETVALUE" not in out and "***" in out,
          "an error message that repeats the key is printed with the key masked")


def test_call_never_prints_an_exception_message() -> None:
    real = urllib.request.urlopen

    def boom(*args, **kwargs):
        raise ValueError("Invalid header value b'Token AIzaSECRETVALUE\\n'")

    urllib.request.urlopen = boom
    try:
        status, text = probe.call("https://example.org", {"Authorization": "Token AIzaSECRETVALUE"})
    finally:
        urllib.request.urlopen = real
    check(status == 0 and text == "ValueError", f"an exception is reported by its type only ({text!r})")


if __name__ == "__main__":
    real_call = probe.call
    test_call_never_prints_an_exception_message()
    test_models_used()
    test_full_run()
    test_problems_are_reported()
    probe.call = real_call
    print("ALL PASSED")
