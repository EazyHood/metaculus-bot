"""The cut criterion: stop the bot when it is not paying its way.

Rule: if the bot scores below the median in two MiniBench rounds in a row, it stops.

- A round counts once its leaderboard is final (every question resolved) and the bot
  answered at least half of its questions. A round joined halfway is not held
  against the bot.
- The median is taken over the bots that also answered at least half of the round.
- "Stops" means: the chain workflow is disabled and an issue is opened with the
  numbers. The watchdog leaves a disabled chain alone. To start again, enable the
  workflow and run the watchdog.

Only reads public leaderboards, plus one call that tells which account the token
belongs to. Uses the standard library alone, so the workflow needs no install.

    python cut_check.py             # report
    python cut_check.py --enforce   # report and, on "stop", disable the chain
"""

import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from typing import Callable

API = os.getenv("METACULUS_API_BASE_URL", "https://www.metaculus.com/api").rstrip("/")
CHAIN_WORKFLOW = "run_bot_on_tournament.yaml"
MIN_SHARE_OF_QUESTIONS = 0.5
ROUNDS_BELOW_MEDIAN_TO_STOP = 2
WEEKS_TO_LOOK_BACK = 14


def fetch(path: str) -> dict | list | None:
    """GET a Metaculus API path. None when it does not exist."""
    headers = {"User-Agent": "metaculus-bot-cut-check"}
    token = os.getenv("METACULUS_TOKEN")
    if token:
        headers["Authorization"] = f"Token {token}"
    request = urllib.request.Request(f"{API}{path}", headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise
    finally:
        time.sleep(0.3)


def standing(leaderboard: dict, user_id: int) -> dict | None:
    """Where the bot stands among the bots that answered at least half of a round.
    None if the bot is not one of them."""
    entries = [entry for entry in leaderboard.get("entries", []) if entry.get("user")]
    most = max((entry.get("coverage") or 0 for entry in entries), default=0)
    comparable = [
        entry
        for entry in entries
        if (entry.get("coverage") or 0) >= most * MIN_SHARE_OF_QUESTIONS
    ]
    mine = next((entry for entry in comparable if entry["user"]["id"] == user_id), None)
    if mine is None:
        return None
    scores = sorted((entry["score"] for entry in comparable), reverse=True)
    median = statistics.median(scores)
    return {
        "score": mine["score"],
        "median": median,
        "rank": scores.index(mine["score"]) + 1,
        "bots": len(scores),
        "questions": mine.get("coverage"),
        "below_median": mine["score"] < median,
    }


def verdict(rounds: list[dict]) -> str:
    """`rounds` holds the counted rounds, newest first."""
    recent = rounds[:ROUNDS_BELOW_MEDIAN_TO_STOP]
    if len(recent) < ROUNDS_BELOW_MEDIAN_TO_STOP:
        return "not enough rounds"
    return "stop" if all(item["below_median"] for item in recent) else "continue"


def round_slugs(today: date) -> list[str]:
    """MiniBench rounds start on a Monday and a finished round is filed under
    minibench-YYYY-MM-DD. Newest first."""
    monday = today - timedelta(days=today.weekday())
    return [
        f"minibench-{(monday - timedelta(weeks=weeks)).isoformat()}"
        for weeks in range(WEEKS_TO_LOOK_BACK)
    ]


def counted_rounds(user_id: int, today: date, get: Callable = fetch) -> list[dict]:
    rounds = []
    for slug in round_slugs(today):
        project = get(f"/projects/tournaments/{slug}/")
        if not project:
            continue
        boards = get(f"/leaderboards/project/{project['id']}/") or []
        board = boards[0] if boards else {}
        if not board.get("finalized"):
            continue
        result = standing(board, user_id)
        if result:
            rounds.append({"round": slug, **result})
    return rounds


def report(username: str, rounds: list[dict], outcome: str) -> str:
    lines = [f"### Cut criterion for {username}: {outcome}", ""]
    if rounds:
        lines += [
            "| Round | Questions | Score | Median | Rank | Below the median |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        lines += [
            f"| {item['round']} | {item['questions']} | {item['score']:.1f} | "
            f"{item['median']:.1f} | {item['rank']} of {item['bots']} | "
            f"{'yes' if item['below_median'] else 'no'} |"
            for item in rounds
        ]
    else:
        lines.append("No final MiniBench round with at least half of its questions answered yet.")
    lines += [
        "",
        f"Rule: below the median in {ROUNDS_BELOW_MEDIAN_TO_STOP} rounds in a row stops the bot. "
        "A round counts when its leaderboard is final and the bot answered at least half of it.",
    ]
    return "\n".join(lines)


def stop_the_bot(text: str) -> None:
    repo = os.environ["GITHUB_REPOSITORY"]
    subprocess.run(["gh", "workflow", "disable", CHAIN_WORKFLOW, "--repo", repo], check=True)
    subprocess.run(
        ["gh", "issue", "create", "--repo", repo, "--title",
         "Cut criterion met: the forecasting chain is now disabled", "--body", text],
        check=True,
    )


def main(argv: list[str]) -> int:
    if not os.getenv("METACULUS_TOKEN"):
        print("METACULUS_TOKEN is not set yet: nothing to measure.")
        return 0
    me = fetch("/users/me/")
    rounds = counted_rounds(me["id"], date.today())
    outcome = verdict(rounds)
    text = report(me.get("username", str(me["id"])), rounds, outcome)
    print(text)
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")
    if outcome == "stop" and "--enforce" in argv:
        stop_the_bot(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
