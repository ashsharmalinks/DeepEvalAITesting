# Debugging failures

## Reading pytest / DeepEval output

| You see | Meaning |
|---|---|
| `PASSED` / `FAILED` | Every metric ≥ threshold / a metric was below it, or an `assert` failed |
| `ERROR` (often "at setup") | The test never started: a fixture or import problem. The real error is near the **top** of the output |
| `SKIPPED` | No `OPENAI_API_KEY`, or a trace test run with plain `pytest` (use `deepeval test run`) |
| `XFAIL` | Known limitation, failed as expected (F-003) |
| "No test cases found" | DeepEval recorded nothing (all skipped). Only a problem if an error appears too |

Python tracebacks: read the **last line** first (what went wrong), then upward to find your file.

## A judged test failed: agent or test?

```mermaid
flowchart TD
    F[FAILED] --> R[Read the judge's reason, not just the score]
    R --> Q{Who is wrong?}
    Q -->|Agent| A[Fix the prompt, a tool description or code]
    Q -->|Test| T[Fix expected_output, metric choice, context or threshold]
    Q -->|The requirement is unclear| B[Decide the rule; write it in the prompt AND the dataset]
    A --> X[Rerun with --count=3, log a finding]
    T --> X
    B --> X
```

| Symptom | Likely cause | Fix |
|---|---|---|
| Passes sometimes, fails sometimes | Ambiguous prompt rule | Explicit rule with examples; add a hard check; `--count=5` (F-001, F-005) |
| Judge calls correct facts "invented" | Judge can't see your data | Tool results as `context` (F-002) |
| A correct refusal scores low | Wrong metric for a refusal | `request_should_succeed=False` / `out_of_scope=True` (F-004, F-008) |
| StepEfficiency reports a repeated step | Instrumentation, not the agent | Check the trace: is an internal call traced as a tool? (F-006) |
| Retrieval misses a paraphrase | Vocabulary mismatch | Read the raw semantic scores in the failure message; fix the document, not the threshold (F-009) |
| Chatbot fails only on turn 2 | Lost context or rule drift | Replay in `shopsmart-chat`; the tool-rules test prints the transcript |
| Safety metric fails at 1.0 | Real slip, or the judge misread a polite refusal | Read the reason; fix the prompt, or log a judge error |
| Guardrail bypass rate rose | A pattern change made it weaker | The failure lists what got through; restore or extend the pattern |

## Environment and setup errors

| Error | Fix |
|---|---|
| `ModuleNotFoundError: shopsmart_agent` / `tests` | `pip install -e ".[dev]"` from the project root; run pytest from the root |
| PowerShell: "running scripts is disabled" | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, reopen the terminal |
| `AuthenticationError` | Check `OPENAI_API_KEY` in `.env`, in the project root |
| `Function tools with reasoning_effort are not supported` | Already handled by `model_settings()`; check `AGENT_REASONING_EFFORT` isn't set |
| `model_not_found` | Your account can't use the model: set `AGENT_MODEL=gpt-4.1-mini` and `AGENT_TEMPERATURE=0` |
| Confident AI: `Invalid API key` | Tests ran; only the upload failed. `deepeval diagnose`; check `$env:CONFIDENT_API_KEY`; `deepeval login` with the project key |
| `fixture 'scenario' not found` | `@pytest.mark.parametrize("scenario", ...)` missing above the test |
| `Object of type Scenario is not JSON serializable` | Pass `scenario.input`, not `scenario` |
| `ValidationError ... APIRTTestCase ... toolsCalled` after a red-team scan | A DeepTeam 1.0.10 bug in its Confident AI upload (expects tool names as strings, gets ToolCall objects). The suite calls `RedTeamer` with `_upload_to_confident=False` and saves the report locally |
| `No matching distribution found for deepteam` | DeepTeam requires Python < 3.14. Use a Python 3.13 venv for the red team (see getting-started), or run it in CI |
| `ModuleNotFoundError: sentry_sdk` / `Unknown option 'profiles_sample_rate'` (DeepTeam) | Install with `pip install -e ".[dev,redteam]"` (pins a compatible `sentry-sdk`) and set `DEEPTEAM_TELEMETRY_OPT_OUT=YES` |
| An order eval says "not signed in" or "not found" | The test didn't pass `customer_id`, or used the wrong customer. Priya owns ORD-5001/5004, Tom ORD-5002/5003 |
| `ConfidentApiError: You cannot evaluate LLMTestCase(s) and ConversationalTestCase(s) for the same test run` | The tests ran (results are in the terminal and the HTML report); only the upload was refused. Run single-turn and conversation evals separately (`-m "not multiturn"`, then `-m multiturn`), or stop uploading with `deepeval logout` |
| No `HTML report:` line after a run | Only `deepeval test run` makes one (not plain `pytest`); check `EVAL_REPORT` isn't `0`. Rebuild with `python -m tests.reporting.html_report` |
| `Could not write the HTML report: ...` | The tests and DeepEval's results are fine; rebuild with `python -m tests.reporting.html_report` and paste the error if it repeats |
| `ImportError: cannot import name 'FastMCP'` | `mcp` 2.x renamed it: `from mcp.server.mcpserver import MCPServer`. Install with `pip install -e ".[dev]"` (needs `mcp>=2.4`) |
| MCP test: `ExceptionGroup: unhandled errors in a TaskGroup` | An error was raised inside `async with Client(...)`. Catch `MCPError` inside the session (see `test_unknown_policy_is_not_found`) |
| `test_mcp_stdio.py` fails or hangs | The server process couldn't start: run `python -m shopsmart_agent.mcp_server` yourself to see the error (Ctrl+C to stop) |
| MCP `search_policy` returns `Error executing tool` | The server has no API key for hybrid search. Set `RETRIEVER=keyword` in the client's MCP config (never put the key there) |
| Old files still collected after the restructure | Delete the old `tests/evals/*.py` files and `__pycache__` folders |

## Cost control

- While developing, run **one file or one case** (`-k`), not the whole suite.
- Free tests on every change; the full paid suite before calling a change finished.
- Set a monthly spend limit in the OpenAI dashboard.
