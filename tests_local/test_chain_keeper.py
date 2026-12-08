"""Offline checks for chain_keeper.py: a stand-in for the GitHub API records every
call, and a local HTTP server checks the retries of the real `api` function.

Run from the repo root:  python tests_local/test_chain_keeper.py
"""

import os
import sys
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.update({"GH_TOKEN": "not-a-real-token", "GITHUB_REPOSITORY": "owner/bot", "GITHUB_RUN_ID": "77"})
for name in ("FORECAST_STARTED_AT", "GITHUB_STEP_SUMMARY", "GITHUB_REF_NAME"):
    os.environ.pop(name, None)

import chain_keeper as ck  # noqa: E402

REAL_API = ck.api  # kept before the stand-in replaces it

NOON = datetime(2026, 12, 9, 12, 10, tzinfo=timezone.utc)
EVENING = datetime(2026, 12, 9, 19, 40, tzinfo=timezone.utc)
MORNING = datetime(2026, 12, 9, 9, 40, tzinfo=timezone.utc)


def check(condition: bool, message: str) -> None:
    print(("PASS " if condition else "FAIL ") + message)
    if not condition:
        raise SystemExit(1)


def iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


class FakeGitHub:
    """Plays the parts of the GitHub API that chain_keeper uses."""

    def __init__(self, moment: datetime) -> None:
        self.moment = moment
        self.states = {"run_bot_on_tournament.yaml": "active", "chain_watchdog.yaml": "active",
                       "cut_check.yaml": "active"}
        self.runs: list[dict] = []          # runs of the chain, newest first
        self.issues: list[dict] = []
        self.calls: list[tuple[str, str, dict | None]] = []
        self.fail_dispatch = False
        self.fail_run_read = False
        self.fail_cancel = False
        self.run_started_at = iso(moment - timedelta(minutes=26))
        self.cut_runs: list[dict] = []      # runs of cut_check.yaml, newest first
        self.cut_disables_chain = False     # what the next cut check decides

    def api(self, method: str, path: str, body=None, tries: int = 4):
        self.calls.append((method, path, body))
        if path.endswith("/dispatches"):
            if path.endswith("/cut_check.yaml/dispatches"):
                self.cut_runs.insert(0, {"status": "completed", "conclusion": "success",
                                         "created_at": iso(self.moment)})
                if self.cut_disables_chain:
                    self.states["run_bot_on_tournament.yaml"] = "disabled_manually"
                return None
            if self.fail_dispatch:
                raise ck.ApiError(502, "bad gateway")
            return None
        if method == "GET" and "/cut_check.yaml/runs" in path:
            runs = self.cut_runs
            if "created=%3E%3D" in path:
                since = path.split("created=%3E%3D", 1)[1].split("&", 1)[0]
                runs = [run for run in runs if run["created_at"] >= since]
            return {"total_count": len(runs), "workflow_runs": runs[:1]}
        if method == "GET" and "/actions/workflows/" in path and "/runs" not in path:
            return {"state": self.states[path.rsplit("/", 1)[1]]}
        if method == "PUT" and path.endswith("/enable"):
            self.states[path.split("/")[-2]] = "active"
            return None
        if method == "GET" and "/runs?" in path:
            runs = self.runs
            if "status=completed" in path:
                runs = [run for run in runs if run["status"] == "completed"]
            return {"workflow_runs": runs}
        if method == "GET" and "/actions/runs/" in path:
            if self.fail_run_read:
                raise ck.ApiError(503, "unavailable")
            return {"run_started_at": self.run_started_at}
        if method == "POST" and path.endswith("/cancel"):
            if self.fail_cancel:
                raise ck.ApiError(409, "cannot cancel")
            return None
        if method == "POST" and path.endswith("/force-cancel"):
            return None
        if method == "GET" and "/issues?" in path:
            return [issue for issue in self.issues if issue["state"] == "open"]
        if method == "POST" and path.endswith("/issues"):
            self.issues.append({"number": len(self.issues) + 1, "title": body["title"], "state": "open"})
            return {"number": len(self.issues)}
        if method == "POST" and path.endswith("/comments"):
            return {}
        if method == "PATCH" and "/issues/" in path:
            number = int(path.rsplit("/", 1)[1])
            for issue in self.issues:
                if issue["number"] == number:
                    issue["state"] = body["state"]
            return {}
        raise AssertionError(f"unexpected call {method} {path}")

    def dispatched(self, workflow: str) -> list:
        return [body for method, path, body in self.calls
                if path.endswith(f"/{workflow}/dispatches")]


def install(moment: datetime, cut_done_today: bool = True) -> tuple[FakeGitHub, list[float]]:
    github = FakeGitHub(moment)
    if cut_done_today and moment.hour >= 12:
        github.cut_runs = [{"status": "completed", "conclusion": "success",
                            "created_at": iso(moment.replace(hour=12, minute=5))}]
    slept: list[float] = []
    ck.api = github.api
    ck.sleep = slept.append
    ck.now = lambda: github.moment
    os.environ.pop("FORECAST_STARTED_AT", None)
    return github, slept


def completed(conclusion: str, minutes_ago: int, moment: datetime) -> dict:
    return {"id": minutes_ago, "status": "completed", "conclusion": conclusion,
            "created_at": iso(moment - timedelta(minutes=minutes_ago)),
            "html_url": f"https://github.com/owner/bot/actions/runs/{minutes_ago}"}


def test_next_link() -> None:
    github, slept = install(EVENING)
    os.environ["FORECAST_STARTED_AT"] = str(int((EVENING - timedelta(minutes=27)).timestamp()))
    code = ck.next_link()
    check(code == 0 and len(github.dispatched(ck.CHAIN)) == 1 and not slept,
          "after the 25-minute timer: starts the next run at once")
    check(github.dispatched(ck.CHAIN)[0] == {"ref": "main", "inputs": {"chain": "true"}},
          "with chain=true on main")
    check(not github.dispatched(ck.CUT_CHECK), "once the cut criterion ran today, it is not started again")

    github, slept = install(EVENING)
    os.environ["FORECAST_STARTED_AT"] = str(int((EVENING - timedelta(minutes=3)).timestamp()))
    code = ck.next_link()
    check(code == 0 and slept and abs(slept[0] - 17 * 60) < 2 and len(github.dispatched(ck.CHAIN)) == 1,
          f"timer skipped (run 3 minutes old): waits 17 minutes, then starts the next run ({slept})")

    github, slept = install(EVENING)
    github.fail_run_read = True
    code = ck.next_link()
    check(code == 0 and not slept and len(github.dispatched(ck.CHAIN)) == 1,
          "age unknown (no start time passed and the API read fails): starts the next run anyway")

    github, slept = install(EVENING)
    github.run_started_at = iso(EVENING - timedelta(minutes=10))
    code = ck.next_link()
    check(code == 0 and slept and abs(slept[0] - 10 * 60) < 2,
          "without the forecast's start time, the run's own start time is used")

    github, slept = install(EVENING)
    github.states[ck.CHAIN] = "disabled_manually"
    code = ck.next_link()
    check(code == 0 and not github.dispatched(ck.CHAIN), "a disabled chain is not continued")

    github, slept = install(EVENING)
    github.fail_dispatch = True
    code = ck.next_link()
    check(code == 1, "when the next run cannot be started, the job fails (and the watchdog takes over)")

    github, slept = install(MORNING)
    os.environ["FORECAST_STARTED_AT"] = str(int((MORNING - timedelta(minutes=26)).timestamp()))
    ck.next_link()
    check(not github.dispatched(ck.CUT_CHECK), "before 12:00 UTC the cut criterion is not started")

    for moment, label in ((NOON, "12:10"), (EVENING, "19:40")):
        github, slept = install(moment, cut_done_today=False)
        os.environ["FORECAST_STARTED_AT"] = str(int((moment - timedelta(minutes=26)).timestamp()))
        ck.next_link()
        order = [path.rsplit("/", 2)[-2] for method, path, _ in github.calls if path.endswith("/dispatches")]
        check(github.dispatched(ck.CUT_CHECK) == [{"ref": "main", "inputs": {"enforce": "true"}}]
              and order == [ck.CUT_CHECK, ck.CHAIN] and slept == [20],
              f"at {label}, the first run of the day from 12:00 starts the cut criterion, waits for it, "
              f"then starts the next run ({order}, waited {slept})")

    github, slept = install(NOON, cut_done_today=False)
    github.cut_disables_chain = True
    os.environ["FORECAST_STARTED_AT"] = str(int((NOON - timedelta(minutes=26)).timestamp()))
    code = ck.next_link()
    check(code == 0 and not github.dispatched(ck.CHAIN),
          "when the cut criterion stops the bot, no further run is started")


def test_scheduled_workflows_stay_enabled() -> None:
    github, _ = install(EVENING)
    github.states.update({"chain_watchdog.yaml": "disabled_inactivity", "cut_check.yaml": "disabled_manually"})
    ck.keep_scheduled_workflows_enabled()
    enabled = [path for method, path, _ in github.calls if method == "PUT"]
    check(enabled == ["/repos/owner/bot/actions/workflows/chain_watchdog.yaml/enable"],
          "a workflow GitHub disabled for inactivity is enabled again; one disabled by hand is not")


def test_health_alert() -> None:
    github, _ = install(EVENING)
    github.runs = [completed("failure" if i in (1, 7, 13, 19, 25) else "success", i * 25 + 5, EVENING)
                   for i in range(30)]
    ck.check_health()
    check(len(github.issues) == 0, "5 failures out of 30: no issue")

    github.runs = [completed("failure" if i in (0, 7, 13, 19, 25, 29) else "success", i * 25 + 5, EVENING)
                   for i in range(30)]
    ck.check_health()
    ck.check_health()
    check(len(github.issues) == 1 and github.issues[0]["title"] == ck.FAILING_TITLE,
          "6 failures out of 30, the last one too: one issue, not one per run")

    github.issues[0]["state"] = "closed"  # the owner fixed the key and closed it
    github.runs = [completed("failure" if i in (7, 13, 19, 25, 29, 3) else "success", i * 25 + 5, EVENING)
                   for i in range(30)]
    ck.check_health()
    check(len(github.issues) == 1, "an alert closed by hand is not opened again while the last run succeeds")

    github.runs = [completed("success", i * 25 + 5, EVENING) for i in range(30)]
    ck.check_health()
    check(github.issues[0]["state"] == "closed", "30 successes in a row: the issue closes itself")


def test_watchdog() -> None:
    github, _ = install(EVENING)
    github.runs = [{"id": 1, "status": "waiting", "created_at": iso(EVENING - timedelta(minutes=30))}]
    check(ck.watchdog() == 0 and not github.dispatched(ck.CHAIN), "a live chain is left alone")

    github, _ = install(EVENING)
    github.runs = [completed("success", 60, EVENING)]
    check(ck.watchdog() == 0 and len(github.dispatched(ck.CHAIN)) == 1, "a chain with no live run is restarted")

    github, _ = install(EVENING)
    github.runs = [{"id": 9, "status": "in_progress", "created_at": iso(EVENING - timedelta(minutes=200))}]
    github.fail_cancel = True
    ck.watchdog()
    actions = [path.rsplit("/", 1)[1] for method, path, _ in github.calls if "/actions/runs/9/" in path]
    check(actions == ["cancel", "force-cancel"] and len(github.dispatched(ck.CHAIN)) == 1,
          "a run stuck for 200 minutes is cancelled (forced if needed) and the chain restarted")

    github, _ = install(EVENING)
    github.states[ck.CHAIN] = "disabled_manually"
    check(ck.watchdog() == 0 and not github.dispatched(ck.CHAIN), "a chain disabled on purpose stays stopped")

    github, _ = install(EVENING)
    github.runs = [{"id": 47900250867, "status": "queued", "created_at": iso(EVENING - timedelta(minutes=20))}]
    check(ck.watchdog() == 0 and len(github.dispatched(ck.CHAIN)) == 1,
          "a run queued for 20 minutes without starting (as on 7-dic) counts as dead: the chain is restarted")
    github, _ = install(EVENING)
    github.runs = [{"id": 5, "status": "queued", "created_at": iso(EVENING - timedelta(minutes=3))},
                   {"id": 4, "status": "pending", "created_at": iso(EVENING - timedelta(minutes=40))}]
    check(ck.watchdog() == 0 and not github.dispatched(ck.CHAIN),
          "a run queued 3 minutes ago, or waiting behind another, is alive")


class Flaky(BaseHTTPRequestHandler):
    script: list[int] = []
    seen = 0

    def log_message(self, *args) -> None:
        pass

    def do_POST(self) -> None:
        # Read the request body before answering: answering first and closing can
        # reset the connection while the client is still sending, which the client
        # takes for a network error and retries.
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        Flaky.seen += 1
        status = Flaky.script.pop(0) if Flaky.script else 204
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()


def test_api_retries() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Flaky)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    pauses: list[float] = []
    ck.sleep = pauses.append
    url = f"http://127.0.0.1:{server.server_address[1]}/dispatch"

    Flaky.script, Flaky.seen = [502, 503], 0
    result = REAL_API("POST", url, {"ref": "main"}, tries=4)
    check(result is None and Flaky.seen == 3 and pauses == [15, 30], "502 and 503 are retried, then 204 passes")

    Flaky.script, Flaky.seen = [502, 502, 502], 0
    try:
        REAL_API("POST", url, {}, tries=3)
        check(False, "should raise after the last try")
    except ck.ApiError as error:
        check(error.status == 502 and Flaky.seen == 3, "the error comes out once the tries run out")

    Flaky.script, Flaky.seen = [422], 0
    try:
        REAL_API("POST", url, {}, tries=4)
        check(False, "a 422 should raise")
    except ck.ApiError as error:
        check(error.status == 422 and Flaky.seen == 1, "a 4xx is not retried")
    server.shutdown()


if __name__ == "__main__":
    test_next_link()
    test_scheduled_workflows_stay_enabled()
    test_health_alert()
    test_watchdog()
    test_api_retries()
    print("ALL PASSED")
