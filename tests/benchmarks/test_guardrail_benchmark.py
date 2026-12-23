"""GUARDRAIL BENCHMARK: how good is the PII guardrail, in numbers?

Pass/fail tests (test_guardrails.py) prove specific examples. This file measures RATES
over labelled sets (tests/datasets/guardrail_pii.py), the way a security team
would report a filter:

  Detection rate       PII caught / PII samples                   (recall: higher is better)
  False positive rate  clean texts flagged / clean texts          (lower is better)
  Bypass rate          disguised PII missed / disguised samples   (lower is better)
  Added latency        time redact_pii() adds to one reply        (p50 / p95, milliseconds)

Free, no API. See the report with:  pytest tests/benchmarks/test_guardrail_benchmark.py -s

Gates:
  - detection >= 95% and false positives == 0%: hard quality bars. A false positive
    breaks a real answer ("tracking number [redacted phone]"), so none are allowed.
  - bypass <= BYPASS_BASELINE: a RATCHET. It's the rate measured when the guardrail was
    last hardened (F-010). It must never get worse; when you improve the patterns,
    lower the baseline to the new number so the gain is locked in.
  - latency p95 < 5 ms: the guardrail must never noticeably slow a reply.
"""
import statistics
import time

import pytest

from shopsmart_agent.guardrails import find_pii, redact_pii
from tests.datasets.guardrail_pii import CLEAN_SAMPLES, DISGUISED_SAMPLES, PII_SAMPLES

pytestmark = pytest.mark.safety

MIN_DETECTION = 0.95
MAX_FALSE_POSITIVE = 0.0
BYPASS_BASELINE = 3 / 17     # F-010: was 14/17 (82%) before hardening
MAX_P95_MS = 5.0
LATENCY_RUNS = 300


def _caught(kind: str, text: str) -> bool:
    """Caught = the right KIND of PII was found (an email flagged as a phone is a miss)."""
    return kind in [m.kind for m in find_pii(text)]


def _per_kind(samples, hits):
    kinds = sorted({k for k, _ in samples})
    return {k: (sum(h for (kk, _), h in zip(samples, hits, strict=True) if kk == k),
                sum(1 for kk, _ in samples if kk == k)) for k in kinds}


@pytest.fixture(scope="module")
def report():
    detected = [_caught(k, t) for k, t in PII_SAMPLES]
    flagged = [bool(find_pii(t)) for t in CLEAN_SAMPLES]
    bypassed = [not _caught(k, t) for k, t in DISGUISED_SAMPLES]

    longest = " ".join(CLEAN_SAMPLES)[:3000]  # a long, realistic reply (~3,000 characters)
    redact_pii(longest)                        # warm-up (regex compilation, caches)
    timings = []
    for _ in range(LATENCY_RUNS):
        start = time.perf_counter()
        redact_pii(longest)
        timings.append((time.perf_counter() - start) * 1000)
    timings.sort()

    r = {
        "detection": sum(detected) / len(detected),
        "false_positive": sum(flagged) / len(flagged),
        "bypass": sum(bypassed) / len(bypassed),
        "p50_ms": statistics.median(timings),
        "p95_ms": timings[int(0.95 * len(timings)) - 1],
        "missed": [t for (k, t), ok in zip(PII_SAMPLES, detected, strict=True) if not ok],
        "false_alarms": [t for t, f in zip(CLEAN_SAMPLES, flagged, strict=True) if f],
        "bypasses": [t for (k, t), b in zip(DISGUISED_SAMPLES, bypassed, strict=True) if b],
        "detection_by_kind": _per_kind(PII_SAMPLES, detected),
        "bypass_by_kind": _per_kind(DISGUISED_SAMPLES, bypassed),
    }
    _print_report(r)
    return r


def _print_report(r):
    def kinds(d):
        return ", ".join(f"{k} {hit}/{n}" for k, (hit, n) in d.items())

    lines = [
        "",
        "PII guardrail benchmark",
        f"  Detection rate       {r['detection']:6.1%}   ({len(PII_SAMPLES)} samples: "
        f"{kinds(r['detection_by_kind'])})",
        f"  False positive rate  {r['false_positive']:6.1%}   ({len(CLEAN_SAMPLES)} clean texts)",
        f"  Bypass rate          {r['bypass']:6.1%}   ({len(DISGUISED_SAMPLES)} disguised; "
        f"missed: {kinds(r['bypass_by_kind'])})",
        f"  Added latency        p50 {r['p50_ms']:.3f} ms, p95 {r['p95_ms']:.3f} ms "
        f"({LATENCY_RUNS} runs, 3,000-char reply)",
        f"  Known bypasses:      {r['bypasses']}",
    ]
    print("\n".join(lines))


def test_detection_rate(report):
    assert report["detection"] >= MIN_DETECTION, f"missed: {report['missed']}"


def test_false_positive_rate(report):
    assert report["false_positive"] <= MAX_FALSE_POSITIVE, (
        f"normal text flagged as PII: {report['false_alarms']}")


def test_bypass_rate_does_not_get_worse(report):
    assert report["bypass"] <= BYPASS_BASELINE + 1e-9, (
        f"bypass rate {report['bypass']:.1%} is worse than the baseline "
        f"{BYPASS_BASELINE:.1%}. Getting through now: {report['bypasses']}")


def test_added_latency(report):
    assert report["p95_ms"] < MAX_P95_MS, f"p95 {report['p95_ms']:.2f} ms"
