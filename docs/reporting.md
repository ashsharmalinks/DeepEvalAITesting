# Local HTML report

Every `deepeval test run` writes a self-contained HTML report covering what you would look at in
Confident AI. It's built on your machine and nothing is uploaded.

```text
reports/eval/latest.html                 the newest report: open it in any browser
reports/eval/report_<date>_<time>.html   one per run, kept
reports/deepeval/test_run_*.json         DeepEval's saved results (feeds the report and its history)
```

`reports/` is git-ignored. Each report is one file (no internet needed), so you can email it or
attach it to a CI run.

## What's in it

![A failed RAG case opened in the report: input, outputs, retrieved text and the judge's reason](images/html-report-case.png)

| Tab | Shows |
|---|---|
| **Overview** | Tests passed / failed / skipped, case pass rate (with change since the last run of the same file), metric results, judge cost; every metric ranked weakest first; every failed test with the reason in one line |
| **Test cases** | One row per test: hard checks, judged tests and skips. Expand a row for the input, actual and expected output, retrieved text, tool calls (incl. MCP) with their results, expected tools, conversation turns as chat bubbles, and each metric's score, threshold, pass/fail, reason and **the judge's working**. Search, filter by result / area / metric, expand all, download CSV |
| **Metrics** | Every metric: cases, pass rate, passed / failed / errors, average / min / max score, threshold, score distribution, judge cost. Sortable; click a metric to see its failing cases |
| **History** | Every archived run (pass rate, duration, cost) and a trend line per metric, oldest to newest |

It follows your system's light or dark mode, and prints cleanly (Ctrl+P → Save as PDF).

## How it works

- DeepEval saves each run as JSON in `DEEPEVAL_RESULTS_FOLDER`, which `tests/conftest.py`
  sets to `reports/deepeval/` (override it in `.env`).
- `tests/reporting/collector.py` records pytest's outcome for every test, so hard checks
  (plain asserts) and skips appear too, not only metric results.
- When the run ends, `tests/reporting/html_report.py` joins the two (a DeepEval test case is
  named after the test that made it) and writes the HTML from `report_template.html`.
- Model output is untrusted text, so the data embedded in the page is escaped and only ever
  shown as text, never run as HTML (`tests/unit/test_html_report.py` checks this).

Only `deepeval test run` makes a report; plain `pytest` doesn't.

## Commands

```powershell
deepeval test run tests/evals/rag                    # runs, then writes the report
start reports\eval\latest.html                       # open it (Windows)
python -m tests.reporting.html_report                # rebuild from the newest saved run
python -m tests.reporting.html_report reports\deepeval\test_run_20261223_101500.json
$env:EVAL_REPORT="0"; deepeval test run tests/evals/rag   # one run without a report
```

## Using it instead of Confident AI

To stop uploading altogether, run `deepeval logout`. It removes only the Confident AI key
(from `.env.local` and the other `.env` files); your OpenAI key stays. Without an upload, a run
can mix single-turn and conversation evals, so `deepeval test run tests/evals` works in one go
and writes one report.

| | Confident AI | Local report |
|---|---|---|
| Scores, reasons, inputs / outputs, tool calls, conversations | ✓ | ✓ |
| The judge's working (verbose logs) | ✓ | ✓ |
| Hard checks and skipped tests | – | ✓ |
| Run history and metric trends | ✓ | ✓ (from `reports/deepeval/`) |
| Data leaves your machine | Yes | No |
| Sharing with a team, comments, dataset management, production tracing | ✓ | – |
