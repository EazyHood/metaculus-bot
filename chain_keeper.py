"""Keeps the forecasting chain going. Standard library only.

    python chain_keeper.py next       # last job of every run of the chain
    python chain_keeper.py watchdog   # scheduled safety net

The chain is `run_bot_on_tournament.yaml`: each run forecasts, waits on the timer of
the `chain-timer` environment and then runs `next`, which starts the next run. Two
runs of the chain can never forecast at the same time: the workflow's concurrency
group keeps one run in progress and at most one pending, so an extra start (a click,
the watchdog) simply replaces the pending one.

`next`
- starts the next run at least 20 minutes after this run's forecast began, waiting
  here if the environment timer did not hold (it normally makes the gap 25 minutes);
- does nothing if the chain workflow has been disabled: that is how the bot stops;
- once a day, in the first run from 12:00 UTC, first runs the cut criterion and
  waits for it (the schedule of this repository fires too rarely to trust for it),
  so that a cut stops the chain before another run starts;
- then does housekeeping that never stops the chain: it re-enables the scheduled
  workflows that GitHub turned off for inactivity and opens an issue when the chain
  keeps failing.

`watchdog`
- restarts the chain when no run of it is alive, and cancels a run stuck for hours;
- does the same housekeeping.
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

API = os.getenv("GITHUB_API_URL", "https://api.github.com").rstrip("/")
CHAIN = "run_bot_on_tournament.yaml"
CUT_CHECK = "cut_check.yaml"
SCHEDULED = ("chain_watchdog.yaml", "cut_check.yaml")
MIN_MINUTES_BETWEEN_RUNS = 20
# A healthy run lives about 27 minutes and at most 50 + 25 + 70, plus queueing.
STUCK_AFTER_MINUTES = 180
# A run that has been "queued" this long without starting will never start: on
# 7-dic-2026 one stayed queued, with no jobs, for more than a day, and GitHub answered
# 409 to both cancel and force-cancel. The watchdog then starts the chain anew.
QUEUED_FOR_TOO_LONG_MINUTES = 15
FAILING_TITLE = "The forecasting chain keeps failing"
FAILURES_TO_ALERT = 6  # failed runs among the last 30 finished ones
RUNS_TO_LOOK_AT = 30


def sleep(seconds: float) -> None:  # replaced in the tests
    time.sleep(seconds)


def now() -> datetime:  # replaced in the tests
    return datetime.now(timezone.utc)


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


def api(method: str, path: str, body: dict | None = None, tries: int = 4):
    """One GitHub API call. Retries network errors, 5xx and 429 with growing pauses;
    raises ApiError on any other error and once the tries run out."""
    url = path if path.startswith("http") else f"{API}{path}"
    data = json.dumps(body).encode() if body is not None else None
    headers = {
        "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "metaculus-bot-chain-keeper",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    last = ApiError(0, "no attempt")
    for attempt in range(tries):
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read()
                return json.loads(raw) if raw.strip() else None
        except urllib.error.HTTPError as error:
            message = error.read().decode(errors="replace")[:300]
            last = ApiError(error.code, message)
            if error.code < 500 and error.code != 429:
                raise last
        except (urllib.error.URLError, OSError) as error:
            last = ApiError(0, type(error).__name__)
        if attempt < tries - 1:
            sleep(min(15 * 2**attempt, 120))
    raise last


def repo() -> str:
    return os.environ["GITHUB_REPOSITORY"]


def summary(line: str) -> None:
    print(line)
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n\n")


def workflow_state(workflow: str) -> str | None:
    try:
        return api("GET", f"/repos/{repo()}/actions/workflows/{workflow}")["state"]
    except ApiError as error:
        print(f"Could not read the state of {workflow}: {error}")
        return None


def dispatch(workflow: str, inputs: dict, tries: int) -> None:
    ref = os.getenv("GITHUB_REF_NAME") or "main"
    api(
        "POST",
        f"/repos/{repo()}/actions/workflows/{workflow}/dispatches",
        {"ref": ref, "inputs": inputs},
        tries=tries,
    )


def start_chain(tries: int) -> bool:
    try:
        dispatch(CHAIN, {"chain": "true"}, tries)
        return True
    except ApiError as error:
        summary(f"Could not start the next run of the chain: {error}")
        return False


# ------------------------------------------------------------------ housekeeping


def keep_scheduled_workflows_enabled() -> None:
    """GitHub turns off the scheduled workflows of a public repository after 60 days
    without activity. A workflow that somebody disabled on purpose stays disabled."""
    for workflow in SCHEDULED:
        state = workflow_state(workflow)
        if state == "disabled_inactivity":
            try:
                api("PUT", f"/repos/{repo()}/actions/workflows/{workflow}/enable", tries=2)
                summary(f"{workflow} had been disabled for inactivity: enabled it again.")
            except ApiError as error:
                print(f"Could not enable {workflow}: {error}")


def check_health() -> None:
    """Opens an issue (the owner gets it) when the chain keeps failing, and closes it
    once the last runs are all fine. Runs that skipped because no token is stored
    yet end in success, so they never raise the alarm."""
    runs = api(
        "GET",
        f"/repos/{repo()}/actions/workflows/{CHAIN}/runs?status=completed&per_page={RUNS_TO_LOOK_AT}",
        tries=2,
    )["workflow_runs"][:RUNS_TO_LOOK_AT]
    failed = [run for run in runs if run.get("conclusion") == "failure"]
    # Only while it is still failing: an alert closed by hand after a fix is not
    # opened again just because old failures are still among the last 30 runs.
    still_failing = bool(runs) and runs[0].get("conclusion") == "failure"
    issues = api("GET", f"/repos/{repo()}/issues?state=open&per_page=100", tries=2)
    open_alerts = [
        issue for issue in issues
        if issue.get("title") == FAILING_TITLE and "pull_request" not in issue
    ]
    if len(failed) >= FAILURES_TO_ALERT and still_failing and not open_alerts:
        links = "\n".join(f"- {run['html_url']}" for run in failed[:10])
        api(
            "POST",
            f"/repos/{repo()}/issues",
            {
                "title": FAILING_TITLE,
                "body": (
                    f"{len(failed)} of the last {len(runs)} runs of the forecasting chain failed, "
                    "so questions are probably being missed. Open the most recent one to see "
                    "why: often a key that stopped working (Settings → Secrets) or a model that "
                    "was retired (the repository variable FORECAST_MODELS changes the models "
                    "without touching the code).\n\n"
                    f"{links}\n\n"
                    "This issue closes itself once the last runs succeed again."
                ),
            },
            tries=2,
        )
        summary(f"{len(failed)} of the last {len(runs)} runs failed: opened an issue.")
    elif not failed and open_alerts:
        for issue in open_alerts:
            api(
                "POST",
                f"/repos/{repo()}/issues/{issue['number']}/comments",
                {"body": f"The last {len(runs)} runs succeeded: closing."},
                tries=2,
            )
            api("PATCH", f"/repos/{repo()}/issues/{issue['number']}", {"state": "closed"}, tries=2)
        summary("The chain is healthy again: closed the failure issue.")


CUT_CHECK_WAIT_SECONDS = 360


def cut_check_due(moment: datetime) -> bool:
    """From 12:00 UTC, until the cut criterion has run once that day. A run can take
    longer than an hour with the keys stored, so this is not a time window. If GitHub
    cannot say, it runs: the cut criterion is safe to run twice."""
    if moment.hour < 12:
        return False
    since = moment.strftime("%Y-%m-%dT12:00:00Z")
    try:
        runs = api(
            "GET",
            f"/repos/{repo()}/actions/workflows/{CUT_CHECK}/runs?created=%3E%3D{since}&per_page=1",
            tries=2,
        )
        return not runs.get("total_count")
    except ApiError as error:
        print(f"Could not tell whether the cut criterion ran today ({error}): running it.")
        return True


def daily_cut_check(moment: datetime) -> None:
    """Starts the cut criterion and waits for it to finish (up to 6 minutes), so that a
    cut disables the chain before this run starts the next one."""
    if not cut_check_due(moment):
        return
    try:
        dispatch(CUT_CHECK, {"enforce": "true"}, tries=3)
    except ApiError as error:
        print(f"Could not start the cut criterion: {error}")
        return
    summary("Started the daily cut criterion.")
    waited = 0
    while waited < CUT_CHECK_WAIT_SECONDS:
        sleep(20)
        waited += 20
        try:
            runs = api("GET", f"/repos/{repo()}/actions/workflows/{CUT_CHECK}/runs?per_page=1", tries=2)
        except ApiError:
            continue
        newest = (runs.get("workflow_runs") or [None])[0]
        if (
            newest
            and _parse_time(newest["created_at"]) >= moment - timedelta(minutes=1)
            and newest.get("status") == "completed"
        ):
            summary(f"The cut criterion finished: {newest.get('conclusion')}.")
            return
    print("The cut criterion is still running; going on.")


def housekeeping() -> None:
    steps = [keep_scheduled_workflows_enabled, check_health]
    for step in steps:
        try:
            step()
        except Exception as error:  # housekeeping never stops the chain
            print(f"Housekeeping step failed: {type(error).__name__}: {error}")


# ------------------------------------------------------------------ commands


def run_age_minutes() -> float | None:
    """Minutes since this run's forecast began: the forecast job passes its start
    time, and the run's own start time is the fallback."""
    started = os.getenv("FORECAST_STARTED_AT", "").strip()
    if started.isdigit():
        return (now().timestamp() - int(started)) / 60
    try:
        run = api("GET", f"/repos/{repo()}/actions/runs/{os.environ['GITHUB_RUN_ID']}", tries=3)
        return (now() - _parse_time(run["run_started_at"])).total_seconds() / 60
    except (ApiError, KeyError, TypeError, ValueError) as error:
        print(f"Could not tell how old this run is ({error}): starting the next one now.")
        return None


def next_link() -> int:
    age = run_age_minutes()
    if age is not None and age < MIN_MINUTES_BETWEEN_RUNS:
        wait = (MIN_MINUTES_BETWEEN_RUNS - age) * 60
        summary(
            f"This run is {age:.1f} minutes old: the environment timer did not hold (or "
            f"somebody skipped it), so the next run starts after {wait / 60:.1f} more minutes."
        )
        sleep(wait)
    try:
        daily_cut_check(now())
    except Exception as error:  # the cut check never stops the chain
        print(f"The daily cut check failed: {type(error).__name__}: {error}")
    state = workflow_state(CHAIN)
    if state is not None and state != "active":
        summary(f"The chain workflow is '{state}': not starting another run.")
        housekeeping()
        return 0
    started = start_chain(tries=8)
    housekeeping()
    if started:
        print("Started the next run of the chain.")
        return 0
    return 1


def watchdog() -> int:
    state = workflow_state(CHAIN)
    if state is not None and state != "active":
        summary(f"The chain workflow is '{state}': leaving it stopped.")
        housekeeping()
        return 0
    runs = api("GET", f"/repos/{repo()}/actions/workflows/{CHAIN}/runs?per_page=50", tries=3)[
        "workflow_runs"
    ]
    alive = 0
    for run in runs:
        if run.get("status") == "completed":
            continue
        age = (now() - _parse_time(run["created_at"])).total_seconds() / 60
        never_started = run.get("status") in ("queued", "requested") and age > QUEUED_FOR_TOO_LONG_MINUTES
        if never_started:
            summary(f"Run {run['id']} has been '{run['status']}' for {age:.0f} minutes without starting: "
                    "counting it as dead.")
            continue
        if age > STUCK_AFTER_MINUTES:
            summary(f"Run {run['id']} has been '{run['status']}' for {age:.0f} minutes: cancelling it.")
            for action in ("cancel", "force-cancel"):
                try:
                    api("POST", f"/repos/{repo()}/actions/runs/{run['id']}/{action}", tries=2)
                    break
                except ApiError as error:
                    print(f"Could not {action} run {run['id']}: {error}")
        else:
            alive += 1
    if alive:
        summary(f"The chain is alive: {alive} run(s) in progress.")
    else:
        summary("No run of the chain is alive: starting one.")
        if not start_chain(tries=3):
            housekeeping()
            return 1
    housekeeping()
    return 0


if __name__ == "__main__":
    commands = {"next": next_link, "watchdog": watchdog}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit(f"usage: python chain_keeper.py {'|'.join(commands)}")
    raise SystemExit(commands[sys.argv[1]]())
