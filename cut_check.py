"""The cut criterion: stop the bot when it is not paying its way.

Rule: if the bot scores below the median in two MiniBench rounds in a row, it stops.

- A round counts once its leaderboard is final (every question resolved) and the bot
  answered at least half of its questions. A round that does not count neither
  breaks nor extends a streak: the two rounds compared are the last two that count.
- The median is the one of the leaderboard Metaculus shows: the ranked bots (the
  ones that can win a prize), among those that answered at least half of the round.
  Metaculus's own bots and secondary bots are left out, as on the page.
- "Stops" means: the chain workflow is disabled and an issue is opened with the
  numbers. The watchdog and the chain leave a disabled chain alone.
- A cut is used once. Rounds that started before the last cut issue do not count
  any more, so after the owner starts the bot again it needs two new rounds below
  the median to be cut again. To start again: enable the workflow "Forecast on new
  AI tournament questions" and run it once.

Reads public leaderboards, one call that tells which account the token belongs to,
and the repository's issues. Standard library only, plus the `gh` command that
GitHub's runners have.

    python cut_check.py             # report
    python cut_check.py --enforce   # report and, on "stop", disable the chain

It runs from cut_check.yaml, which the chain starts once a day, in its first run from
12:00 UTC, before starting the next run; the schedule also starts it on Wednesdays.
"""

import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from typing import Callable

API = os.getenv("METACULUS_API_BASE_URL", "https://www.metaculus.com/api").rstrip("/")
CHAIN_WORKFLOW = "run_bot_on_tournament.yaml"
CUT_TITLE = "Cut criterion met: the forecasting chain is now disabled"
MIN_SHARE_OF_QUESTIONS = 0.5
ROUNDS_BELOW_MEDIAN_TO_STOP = 2
WEEKS_TO_LOOK_BACK = 14
RANKED = 1  # Metaculus's ExclusionStatuses: 0 included, 1 ranked without a prize


def fetch(path: str, tries: int = 3) -> dict | list | None:
    """GET a Metaculus API path. None when it does not exist. Retries network
    errors, 429 and 5xx."""
    headers = {"User-Agent": "metaculus-bot-cut-check"}
    token = os.getenv("METACULUS_TOKEN")
    if token:
        headers["Authorization"] = f"Token {token}"
    for attempt in range(tries):
        request = urllib.request.Request(f"{API}{path}", headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            if (error.code < 500 and error.code != 429) or attempt == tries - 1:
                raise
        except (urllib.error.URLError, OSError):
            if attempt == tries - 1:
                raise
        finally:
            time.sleep(0.3)
        time.sleep(10 * (attempt + 1))
    return None


def standing(leaderboard: dict, user_id: int) -> dict | None:
    """Where the bot stands among the ranked bots that answered at least half of a
    round. None if the bot is not among those that answered half of it."""
    entries = [entry for entry in leaderboard.get("entries", []) if entry.get("user")]
    most = max((entry.get("coverage") or 0 for entry in entries), default=0)
    answered_half = [
        entry
        for entry in entries
        if (entry.get("coverage") or 0) >= most * MIN_SHARE_OF_QUESTIONS
    ]
    mine = next((entry for entry in answered_half if entry["user"]["id"] == user_id), None)
    if mine is None:
        return None
    comparable = [
        entry
        for entry in answered_half
        if (entry.get("exclusion_status") or 0) <= RANKED or entry is mine
    ]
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


def round_start(slug: str) -> date:
    return date.fromisoformat(slug.removeprefix("minibench-"))


def round_slugs(today: date) -> list[str]:
    """MiniBench rounds start on a Monday and a finished round is filed under
    minibench-YYYY-MM-DD. Newest first."""
    monday = today - timedelta(days=today.weekday())
    return [
        f"minibench-{(monday - timedelta(weeks=weeks)).isoformat()}"
        for weeks in range(WEEKS_TO_LOOK_BACK)
    ]


def counted_rounds(
    user_id: int, today: date, get: Callable = fetch, after: datetime | None = None
) -> list[dict]:
    """The rounds that count, newest first. With `after` (the last cut), only the
    rounds that started after it."""
    rounds = []
    for slug in round_slugs(today):
        if after is not None and round_start(slug) <= after.date():
            continue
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


def last_cut() -> datetime | None:
    """When the bot was last cut: the newest issue with the cut title, open or not,
    opened by the workflows themselves (anybody can open an issue in a public
    repository). None when there is none or GitHub cannot be asked (a run outside
    Actions)."""
    repo = os.getenv("GITHUB_REPOSITORY")
    if not repo:
        return None
    result = subprocess.run(
        ["gh", "api", f"repos/{repo}/issues?state=all&per_page=100&creator=github-actions%5Bbot%5D",
         "--jq", f'[.[] | select(.title == "{CUT_TITLE}" and (has("pull_request") | not))'
                 ' | .created_at] | max // ""'],
        check=True, capture_output=True, text=True,
    )
    stamp = result.stdout.strip()
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")) if stamp else None


def report(username: str, rounds: list[dict], outcome: str, since: datetime | None) -> str:
    lines = [f"### Cut criterion for {username}: {outcome}", ""]
    if since is not None:
        lines += [f"Counting only the rounds that started after the last cut ({since:%Y-%m-%d}).", ""]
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
        "A round counts when its leaderboard is final and the bot answered at least half of it; "
        "the median is the one of the ranked bots that also answered half.",
    ]
    return "\n".join(lines)


def stop_the_bot(text: str, pause: Callable[[float], None] = time.sleep) -> None:
    """Disables the chain and opens the issue, which is how the owner hears of it and
    what marks the cut as used. If the issue cannot be opened after three tries, the
    chain is enabled again and the check fails: a disabled chain never runs the daily
    check that could repeat the cut, so the bot would stop without a word."""
    repo = os.environ["GITHUB_REPOSITORY"]
    subprocess.run(["gh", "workflow", "disable", CHAIN_WORKFLOW, "--repo", repo], check=True)
    body = (
        text
        + "\n\nThe chain will not start another run. To start the bot again, enable the "
        "workflow \"Forecast on new AI tournament questions\" and run it once. From then "
        "on only the rounds that start after this issue count."
    )
    for attempt in range(3):
        try:
            subprocess.run(
                ["gh", "issue", "create", "--repo", repo, "--title", CUT_TITLE, "--body", body],
                check=True,
            )
            return
        except subprocess.CalledProcessError:
            if attempt < 2:
                pause(60)
    subprocess.run(["gh", "workflow", "enable", CHAIN_WORKFLOW, "--repo", repo], check=True)
    raise RuntimeError("Could not open the cut issue: the chain stays enabled until the next check.")


def main(argv: list[str]) -> int:
    if not os.getenv("METACULUS_TOKEN"):
        print("METACULUS_TOKEN is not set yet: nothing to measure.")
        return 0
    me = fetch("/users/me/")
    since = last_cut()
    rounds = counted_rounds(me["id"], datetime.now(timezone.utc).date(), after=since)
    outcome = verdict(rounds)
    text = report(me.get("username", str(me["id"])), rounds, outcome, since)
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
