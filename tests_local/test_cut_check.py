"""Offline checks for the cut criterion in cut_check.py (no network, no keys).

Run from the repo root:  python tests_local/test_cut_check.py
"""

import os
import sys
from datetime import date, datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cut_check  # noqa: E402

ME = 7


def check(condition: bool, message: str) -> None:
    print(("PASS " if condition else "FAIL ") + message)
    if not condition:
        raise SystemExit(1)


def board(my_score: float | None, my_questions: int = 58, finalized: bool = True) -> dict:
    """Nine other ranked bots with scores 400, 300 ... -400 (median 0), one aggregate
    row without a user, one bot that answered 3 questions with a lucky score, and
    three bots that are not ranked (Metaculus's own, a secondary bot) with low scores."""
    entries = [
        {"user": {"id": 100 + index}, "score": 400.0 - 100 * index, "coverage": 58, "exclusion_status": 0}
        for index in range(9)
    ]
    entries.append({"user": None, "score": 999.0, "coverage": 58, "exclusion_status": 2})
    entries.append({"user": {"id": 500}, "score": 950.0, "coverage": 3, "exclusion_status": 0})
    for index, status in enumerate((2, 3, 4)):
        entries.append({"user": {"id": 600 + index}, "score": -900.0, "coverage": 58, "exclusion_status": status})
    if my_score is not None:
        entries.append({"user": {"id": ME}, "score": my_score, "coverage": my_questions})
    return {"finalized": finalized, "entries": entries}


def test_standing() -> None:
    result = cut_check.standing(board(150.0), ME)
    check(result["bots"] == 10,
          "bots with few questions, aggregate rows and bots that are not ranked are left out of the comparison")
    check(result["rank"] == 4 and result["median"] == 50.0 and not result["below_median"],
          f"score 150 among 10 bots: rank 4, median 50, above it ({result})")
    check(cut_check.standing(board(-150.0), ME)["below_median"], "score -150 is below the median")
    check(cut_check.standing(board(900.0, my_questions=10), ME) is None,
          "a round where the bot answered under half of the questions does not count")
    check(cut_check.standing(board(None), ME) is None, "a round without the bot does not count")


def test_verdict() -> None:
    below, above = {"below_median": True}, {"below_median": False}
    check(cut_check.verdict([]) == "not enough rounds", "no round yet -> not enough rounds")
    check(cut_check.verdict([below]) == "not enough rounds", "one bad round -> not enough rounds")
    check(cut_check.verdict([below, below]) == "stop", "two bad rounds in a row -> stop")
    check(cut_check.verdict([above, below, below]) == "continue", "the newest round is good -> continue")
    check(cut_check.verdict([below, above, below]) == "continue", "bad rounds that are not in a row -> continue")


def test_a_round_that_does_not_count_keeps_the_streak() -> None:
    below = {"below_median": True}
    # Newest first: bad round, a round the bot missed (not in the list), bad round.
    check(cut_check.verdict([below, below]) == "stop",
          "a round that does not count neither breaks nor extends the streak")


def test_rounds_are_read_newest_first() -> None:
    check(cut_check.round_slugs(date(2026, 12, 30))[:3]
          == ["minibench-2026-12-28", "minibench-2026-12-21", "minibench-2026-12-14"],
          "round names are the Mondays, newest first")
    boards = {
        "minibench-2026-12-28": board(-300.0, finalized=False),  # still resolving
        "minibench-2026-12-14": board(-200.0),
        "minibench-2026-11-30": board(-100.0),
        "minibench-2026-11-16": board(300.0),
    }
    ids = {slug: number for number, slug in enumerate(boards, start=1)}

    def get(path: str):
        if path.startswith("/projects/tournaments/"):
            slug = path.split("/")[3]
            return {"id": ids[slug]} if slug in ids else None
        number = int(path.split("/")[3])
        return [boards[next(slug for slug, value in ids.items() if value == number)]]

    rounds = cut_check.counted_rounds(ME, date(2026, 12, 30), get)
    check([item["round"] for item in rounds]
          == ["minibench-2026-12-14", "minibench-2026-11-30", "minibench-2026-11-16"],
          "only final rounds count, and weeks without a round are skipped")
    check(cut_check.verdict(rounds) == "stop", "below the median on 14-dic and 30-nov -> stop")
    text = cut_check.report("my-bot", rounds, "stop", None)
    check("| minibench-2026-12-14 | 58 | -200.0 | -50.0 | 7 of 10 | yes |" in text,
          "the report gives score, median and rank for each round")

    cut = datetime(2026, 12, 16, 12, 10, tzinfo=timezone.utc)
    after = cut_check.counted_rounds(ME, date(2026, 12, 30), get, after=cut)
    check(after == [] and cut_check.verdict(after) == "not enough rounds",
          "after a cut, the rounds that led to it no longer count: no second cut, no second issue")
    later = dict(boards)
    later["minibench-2027-01-11"] = board(-50.0)
    later["minibench-2026-12-28"] = board(-60.0, finalized=True)
    ids.update({"minibench-2027-01-11": 90, "minibench-2026-12-28": 91})
    boards.clear()
    boards.update(later)
    rounds = cut_check.counted_rounds(ME, date(2027, 1, 30), get, after=cut)
    check([item["round"] for item in rounds] == ["minibench-2027-01-11", "minibench-2026-12-28"]
          and cut_check.verdict(rounds) == "stop",
          "two new rounds below the median after the cut cut the bot again")
    check("started after the last cut (2026-12-16)" in cut_check.report("my-bot", rounds, "stop", cut),
          "the report says from when the rounds count")


def test_stopping_the_bot() -> None:
    """gh is replaced: nothing reaches GitHub."""
    import subprocess

    os.environ["GITHUB_REPOSITORY"] = "owner/bot"
    real_run = subprocess.run
    for failures, expected in ((0, ["disable", "create"]), (2, ["disable", "create", "create", "create"]),
                               (3, ["disable", "create", "create", "create", "enable"])):
        commands: list[str] = []
        left = {"failures": failures}

        def fake_run(args, check=False, **kwargs):
            commands.append(args[2] if args[1] in ("workflow", "issue") else args[1])
            if args[1] == "issue" and left["failures"] > 0:
                left["failures"] -= 1
                raise subprocess.CalledProcessError(1, args)
            return subprocess.CompletedProcess(args, 0, "", "")

        subprocess.run = fake_run
        try:
            cut_check.stop_the_bot("report", pause=lambda seconds: None)
            outcome = "returned"
        except RuntimeError:
            outcome = "failed"
        finally:
            subprocess.run = real_run
        check(commands == expected and outcome == ("failed" if failures == 3 else "returned"),
              f"issue failing {failures} time(s): {commands}, {outcome}")
    os.environ.pop("GITHUB_REPOSITORY")


def test_last_cut_reads_only_the_bots_issues() -> None:
    import subprocess

    os.environ["GITHUB_REPOSITORY"] = "owner/bot"
    seen: list[list[str]] = []
    real_run = subprocess.run

    def fake_run(args, **kwargs):
        seen.append(args)
        return subprocess.CompletedProcess(args, 0, "2026-12-16T12:10:00Z\n", "")

    subprocess.run = fake_run
    try:
        when = cut_check.last_cut()
    finally:
        subprocess.run = real_run
        os.environ.pop("GITHUB_REPOSITORY")
    query = " ".join(seen[0])
    check(when == datetime(2026, 12, 16, 12, 10, tzinfo=timezone.utc)
          and "creator=github-actions%5Bbot%5D" in query and "pull_request" in query,
          "the last cut is read from the issues the workflows opened, pull requests left out")


if __name__ == "__main__":
    test_standing()
    test_verdict()
    test_a_round_that_does_not_count_keeps_the_streak()
    test_rounds_are_read_newest_first()
    test_stopping_the_bot()
    test_last_cut_reads_only_the_bots_issues()
    print("ALL PASSED")
