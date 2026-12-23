"""The local HTML report (tests/reporting/): built from DeepEval's saved run + pytest
outcomes. Free. The report shows model output, so it must be impossible for that text to
break the page or run as code."""
import json
import re

from tests.reporting import html_report
from tests.reporting.html_report import build_html, load_history, match_cases, write_report


def run_json(*cases, conversational=(), test_file="tests/evals/agent"):
    return {"testFile": test_file, "testCases": list(cases),
            "conversationalTestCases": list(conversational), "runDuration": 12.5}


def case(name, success=True, output="Refunds take 5-7 business days.", score=0.9, **extra):
    return {"name": name, "input": "How long do refunds take?", "actualOutput": output,
            "success": success, **extra,
            "metricsData": [{"name": "Faithfulness", "score": score, "threshold": 0.8,
                             "success": success, "reason": "Supported.", "evaluationModel": "j"}]}


def make_test(name, outcome="passed", message=None):
    return {"nodeid": f"tests/evals/rag/test_rag.py::{name}", "name": name,
            "file": "tests/evals/rag/test_rag.py", "capability": "rag",
            "outcome": outcome, "duration": 1.0, "message": message}


def embedded_data(html: str) -> dict:
    raw = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)
    return json.loads(raw.group(1))


META = {"title": "t", "test_file": "tests/evals/agent"}


def test_deepeval_cases_attach_to_the_pytest_test_that_made_them():
    tests = [make_test("test_rag[refund-timing]"), make_test("test_rules[refund-timing]"),
             make_test("test_rag[warranty]", "failed")]
    cases = [{"name": "test_rag[warranty]"}, {"name": "test_rag[refund-timing]"}]
    match_cases(tests, cases)
    assert [t["case"] for t in tests] == [1, None, 0]   # hard check has no case


def test_report_holds_every_test_case_metric_and_outcome():
    html = build_html(run_json(case("test_rag[a]"), case("test_rag[b]", False, score=0.4)),
                      [make_test("test_rag[a]"), make_test("test_rag[b]", "failed", "Faithfulness"),
                       make_test("test_skip", "skipped", "OPENAI_API_KEY not set")], [], META)
    data = embedded_data(html)
    assert [t["outcome"] for t in data["tests"]] == ["passed", "failed", "skipped"]
    assert [c["metrics"][0]["score"] for c in data["cases"]] == [0.9, 0.4]


def test_conversations_are_included():
    conv = {"name": "test_conv[x]", "success": True, "metricsData": [],
            "turns": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}
    data = embedded_data(build_html(run_json(conversational=[conv]), [], [], META))
    assert data["cases"][0]["turns"][1]["content"] == "hello"


def test_unknown_fields_from_a_newer_deepeval_are_kept():
    data = embedded_data(build_html(run_json(case("c", futureField={"a": 1})), [], [], META))
    assert data["cases"][0]["extra"] == {"futureField": {"a": 1}}


def test_model_output_cannot_break_out_of_the_page():
    """An LLM reply is untrusted text. '</script>' in it must not end the data block."""
    attack = '</script><script>alert("x")</script><!-- '
    html = build_html(run_json(case("c", output=attack)), [], [],
                      {"title": "<b>t</b>", "test_file": None})
    assert html.count("<script") == 2              # only the report's own two scripts
    assert embedded_data(html)["cases"][0]["actualOutput"] == attack
    assert "<title>&lt;b&gt;t&lt;/b&gt;</title>" in html


def test_history_summarises_archived_runs(tmp_path):
    old = tmp_path / "test_run_20261201_090000.json"
    new = tmp_path / "test_run_20261223_090000.json"
    old.write_text(json.dumps(run_json(case("a", score=0.5), case("b", False, score=0.3))))
    new.write_text(json.dumps(run_json(case("a", score=0.9))))
    import os
    os.utime(old, (1, 1))
    history = load_history(new, results_dir=tmp_path)
    assert [h["when"] for h in history] == ["2026-12-23 09:00:00", "2026-12-01 09:00:00"]
    assert history[0]["current"] and history[0]["passRate"] == 100.0
    assert history[1]["passRate"] == 50.0
    assert history[1]["metrics"] == {"Faithfulness": 0.4}


def test_write_report_creates_a_timestamped_file_and_latest(tmp_path, monkeypatch):
    monkeypatch.setattr(html_report, "RESULTS_DIR", tmp_path)
    run_file = tmp_path / "test_run_20261223_090000.json"
    run_file.write_text(json.dumps(run_json(case("a"))))
    out = tmp_path / "eval"
    path = write_report(run_file, report_dir=out)
    assert path.exists() and (out / "latest.html").read_text() == path.read_text()


def test_a_missing_run_still_gives_a_report_of_pytest_outcomes(tmp_path):
    path = write_report(None, [make_test("test_x", "skipped", "OPENAI_API_KEY not set")],
                        report_dir=tmp_path)
    assert embedded_data(path.read_text())["tests"][0]["outcome"] == "skipped"
