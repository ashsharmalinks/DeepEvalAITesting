"""A local HTML report for DeepEval runs: like Confident AI's dashboard, but one file on
your machine and nothing uploaded.

Where the data comes from:
  - DeepEval saves every `deepeval test run` as JSON (DEEPEVAL_RESULTS_FOLDER, set to
    reports/deepeval/ by tests/conftest.py): each test case with its input, output,
    retrieved text, tool calls or conversation turns, and every metric's score,
    threshold, reason, judge model, cost and the judge's working.
  - pytest's own outcome for every test (tests/reporting/collector.py), so the report
    also covers hard checks that use plain asserts, skips and errors.
  - Older runs in reports/deepeval/ give the History tab (pass rate and metric trends).

The report is built automatically at the end of every `deepeval test run`. By hand:
    python -m tests.reporting.html_report                      # latest archived run
    python -m tests.reporting.html_report reports/deepeval/test_run_20261223_101500.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "reports" / "deepeval"     # DeepEval's archived runs (JSON)
REPORT_DIR = ROOT / "reports" / "eval"          # the HTML reports
TEMPLATE = Path(__file__).with_name("report_template.html")
HISTORY_LIMIT = 30

# Test-case fields shown in their own place in the report; any other field (e.g. new ones
# in a later DeepEval) is still shown, under its own name, so nothing is ever hidden.
KNOWN_FIELDS = {
    "name", "input", "actualOutput", "expectedOutput", "context", "retrievalContext",
    "toolsCalled", "expectedTools", "mcpToolsCalled", "turns", "scenario", "expectedOutcome",
    "chatbotRole", "metricsData", "success", "runDuration", "evaluationCost", "order",
    "flaky", "traceUuid", "trace", "comments", "additionalMetadata", "tags", "datasetAlias",
    "datasetId", "userDescription", "mcpServers", "multimodal", "imagesMapping", "metadata",
}


# ---------------------------------------------------------------- loading
def latest_run_file(results_dir: Path = RESULTS_DIR, since: float | None = None) -> Path | None:
    """The newest archived DeepEval run (optionally only one written after `since`)."""
    files = sorted(results_dir.glob("test_run_*.json"), key=lambda p: p.stat().st_mtime)
    if since is not None:
        files = [f for f in files if f.stat().st_mtime >= since]
    return files[-1] if files else None


def load_run(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _run_time(path: Path) -> str:
    m = re.search(r"test_run_(\d{8})_(\d{6})", path.name)
    if not m:
        return dt.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    return dt.datetime.strptime("".join(m.groups()), "%Y%m%d%H%M%S").strftime("%Y-%m-%d %H:%M:%S")


def _all_cases(run: dict) -> list[dict]:
    return (run.get("testCases") or []) + (run.get("conversationalTestCases") or [])


def summarise_run(path: Path, current: bool = False) -> dict:
    """One row of the History tab."""
    run = load_run(path)
    cases = _all_cases(run)
    passed = sum(1 for c in cases if c.get("success"))
    scores: dict[str, list[float]] = {}
    for c in cases:
        for m in c.get("metricsData") or []:
            if m.get("score") is not None and not m.get("error"):
                scores.setdefault(m["name"], []).append(m["score"])
    return {
        "file": path.name, "when": _run_time(path), "current": current,
        "testFile": run.get("testFile"), "cases": len(cases), "passed": passed,
        "failed": len(cases) - passed,
        "passRate": round(100 * passed / len(cases), 1) if cases else None,
        "duration": run.get("runDuration"),
        "cost": sum(c.get("evaluationCost") or 0 for c in cases) or run.get("evaluationCost"),
        "metrics": {k: round(sum(v) / len(v), 4) for k, v in scores.items()},
    }


def load_history(current: Path | None, results_dir: Path = RESULTS_DIR) -> list[dict]:
    files = sorted(results_dir.glob("test_run_*.json"), key=lambda p: p.stat().st_mtime,
                   reverse=True)[:HISTORY_LIMIT]
    history = []
    for f in files:
        try:
            history.append(summarise_run(f, current=current is not None and f == current))
        except (OSError, ValueError):
            continue                      # a half-written or foreign file: skip it
    return history


# ---------------------------------------------------------------- shaping
def _case(raw: dict) -> dict:
    case = {k: raw.get(k) for k in KNOWN_FIELDS if k in raw and k != "metricsData"}
    case["metrics"] = raw.get("metricsData") or []
    case["success"] = bool(raw.get("success"))
    case["evaluationCost"] = raw.get("evaluationCost") or sum(
        m.get("evaluationCost") or 0 for m in case["metrics"]) or None
    case["extra"] = {k: v for k, v in raw.items()
                     if k not in KNOWN_FIELDS and v not in (None, [], {})}
    return case


def match_cases(tests: list[dict], cases: list[dict]) -> None:
    """Attach each DeepEval test case to the pytest test that produced it. DeepEval names
    an unnamed test case after the test (e.g. `test_mcp_use[damaged-refund]`)."""
    unused: dict[str, list[int]] = {}
    for i, c in enumerate(cases):
        unused.setdefault(c.get("name") or "", []).append(i)
    for t in tests:
        t["case"] = None
        if unused.get(t["name"]):
            t["case"] = unused[t["name"]].pop(0)


def _meta(run: dict, run_file: Path | None, command: str | None, duration: float | None) -> dict:
    try:
        from shopsmart_agent.config import get_settings
        cfg = get_settings()
        agent_model, judge_model = cfg.agent_model, cfg.eval_model
    except Exception:          # the report must never fail because of config
        agent_model = judge_model = None
    try:
        deepeval_version = version("deepeval")
    except PackageNotFoundError:
        deepeval_version = None
    target = run.get("testFile") or "DeepEval run"
    return {
        "title": f"ShopSmart evaluation report: {target}",
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "test_file": run.get("testFile"), "run_file": run_file.name if run_file else None,
        "command": command, "agent_model": agent_model, "judge_model": judge_model,
        "deepeval_version": deepeval_version,
        "duration_s": run.get("runDuration") if run.get("runDuration") is not None else duration,
    }


def build_html(run: dict, tests: list[dict], history: list[dict], meta: dict) -> str:
    cases = [_case(c) for c in _all_cases(run)]
    match_cases(tests, cases)
    data = {"meta": meta, "tests": tests, "cases": cases, "history": history}
    # JSON inside <script>: model output is untrusted, so every "<" (and ">", "&") becomes a
    # \u escape. Still the same JSON, but no text can end the script block or open a tag.
    payload = (json.dumps(data, default=str, ensure_ascii=False)
               .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))
    template = TEMPLATE.read_text(encoding="utf-8")
    title = (meta["title"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    return template.replace("__TITLE__", title).replace("__DATA__", payload)


def write_report(run_file: Path | None, tests: list[dict] | None = None,
                 command: str | None = None, duration: float | None = None,
                 report_dir: Path = REPORT_DIR) -> Path:
    """Write reports/eval/report_<time>.html and a copy at reports/eval/latest.html."""
    run = load_run(run_file)
    tests = tests if tests is not None else tests_from_run(run)
    html = build_html(run, tests, load_history(run_file), _meta(run, run_file, command, duration))
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = report_dir / f"report_{stamp}.html"
    path.write_text(html, encoding="utf-8")
    shutil.copyfile(path, report_dir / "latest.html")
    return path


def tests_from_run(run: dict) -> list[dict]:
    """Without pytest's outcomes (report built by hand): one row per DeepEval test case."""
    return [{"nodeid": c.get("name"), "name": c.get("name"), "file": run.get("testFile") or "",
             "capability": "", "outcome": "passed" if c.get("success") else "failed",
             "duration": c.get("runDuration"), "message": None}
            for c in _all_cases(run)]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the local HTML evaluation report.")
    parser.add_argument("run", nargs="?", type=Path,
                        help="a DeepEval run JSON (default: the newest in reports/deepeval/)")
    args = parser.parse_args(argv)
    run_file = args.run or latest_run_file()
    if run_file is None:
        raise SystemExit("No DeepEval runs in reports/deepeval/ yet. "
                         "Run `deepeval test run ...` first.")
    print(f"Report: {write_report(run_file)}")


if __name__ == "__main__":
    main()
