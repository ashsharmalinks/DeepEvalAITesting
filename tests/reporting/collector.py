"""Collects every test's pytest outcome during a `deepeval test run`, then writes the
local HTML report once DeepEval has saved its results.

Why at exit: `deepeval test run` runs pytest first and saves its results AFTER pytest
finishes, in the same process. So the report is written from an atexit hook, when both
the pytest outcomes and DeepEval's saved run exist. Wired up in tests/conftest.py.

Turn it off for one run with:  $env:EVAL_REPORT="0"
"""
from __future__ import annotations

import atexit
import os
import sys
import time
from pathlib import Path

CAPABILITIES = ("agent", "chatbot", "rag", "safety", "mcp")
_tests: dict[str, dict] = {}
_started: float | None = None
_registered = False


def _enabled() -> bool:
    if os.getenv("EVAL_REPORT", "1") == "0":
        return False
    try:
        from deepeval.utils import get_is_running_deepeval
        return bool(get_is_running_deepeval())
    except Exception:
        return False


def start() -> None:
    global _started
    _started = time.time()
    _tests.clear()


def _message(report) -> str | None:
    if report.skipped and isinstance(report.longrepr, tuple):
        return str(report.longrepr[2]).removeprefix("Skipped: ")
    crash = getattr(report.longrepr, "reprcrash", None)
    text = crash.message if crash is not None else getattr(report, "longreprtext", "")
    return (text or "")[-4000:] or None


def record(report) -> None:
    """Keep one result per test: the call phase, or setup/teardown if that's what failed."""
    if not _enabled():
        return
    if report.when != "call" and not (report.failed or report.skipped):
        return
    if report.when == "teardown" and report.nodeid in _tests and not report.failed:
        return
    file, _, name = report.nodeid.partition("::")
    keywords = getattr(report, "keywords", {}) or {}
    outcome = report.outcome
    message = _message(report) if outcome != "passed" else None
    if report.failed and report.when != "call":
        message = f"Error in {report.when}: {message}"
    _tests[report.nodeid] = {
        "nodeid": report.nodeid, "name": name.split("::")[-1], "file": file,
        "capability": next((c for c in CAPABILITIES if c in keywords), ""),
        "outcome": outcome, "duration": round(report.duration, 3), "message": message,
    }


def finish() -> None:
    global _registered
    if _enabled() and not _registered:
        _registered = True
        atexit.register(_write)


def _write() -> None:
    try:
        from tests.reporting.html_report import latest_run_file, write_report

        run_file = latest_run_file(since=(_started or time.time()) - 1)
        command = " ".join([Path(sys.argv[0]).stem, *sys.argv[1:]])
        path = write_report(run_file, list(_tests.values()), command=command,
                            duration=time.time() - (_started or time.time()))
        print(f"\nHTML report: {path}\n             (also reports/eval/latest.html)")
    except Exception as e:   # a report problem must never hide the test results
        print(f"\nCould not write the HTML report: {e}", file=sys.stderr)
