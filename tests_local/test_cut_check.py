"""Offline checks for the cut criterion in cut_check.py (no network, no keys).

Run from the repo root:  python tests_local/test_cut_check.py
"""

import os
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cut_check  # noqa: E402

ME = 7


def check(condition: bool, message: str) -> None:
    print(("PASS " if condition else "FAIL ") + message)
    if not condition:
        raise SystemExit(1)


def board(my_score: float | None, my_questions: int = 58, finalized: bool = True) -> dict:
    """Nine other bots with scores 400, 300 ... -400 (median 0), one aggregate row
    without a user and one bot that answered 3 questions with a lucky score."""
    entries = [
        {"user": {"id": 100 + index}, "score": 400.0 - 100 * index, "coverage": 58}
        for index in range(9)
    ]
    entries.append({"user": None, "score": 999.0, "coverage": 58})
    entries.append({"user": {"id": 500}, "score": 950.0, "coverage": 3})
    if my_score is not None:
        entries.append({"user": {"id": ME}, "score": my_score, "coverage": my_questions})
    return {"finalized": finalized, "entries": entries}


def test_standing() -> None:
    result = cut_check.standing(board(150.0), ME)
    check(result["bots"] == 10, "bots with few questions and aggregate rows are left out of the comparison")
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
    text = cut_check.report("my-bot", rounds, "stop")
    check("| minibench-2026-12-14 | 58 | -200.0 | -50.0 | 7 of 10 | yes |" in text,
          "the report gives score, median and rank for each round")


if __name__ == "__main__":
    test_standing()
    test_verdict()
    test_rounds_are_read_newest_first()
    print("ALL PASSED")
