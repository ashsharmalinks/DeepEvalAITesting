"""Output guardrail: find and redact personal data (PII) before a reply leaves the agent.

Defence in depth. The tools already never give the model customers' emails or other
personal data (data minimisation), and the prompt says never to reveal it. This is the
last line: whatever the model writes, emails, phone numbers, payment card numbers and
UK National Insurance numbers are replaced with "[redacted <type>]" before the
customer sees them, and the agent records what it caught (AgentResult.pii_redacted),
so tests can flag that the MODEL tried to leak even though the customer was protected.

Deterministic and free: regular expressions plus a Luhn checksum for card numbers.
The hard part is precision: order IDs, prices, dates and tracking numbers must NOT be
flagged (see tests/unit/test_guardrails.py).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# Disguised: "tom.becker [at] example [dot] com", "tom.becker at example dot com"
_AT = r"(?:\s*[\[(]\s*at\s*[\])]\s*|\s+at\s+)"
_DOT = r"(?:\s*[\[(]\s*dot\s*[\])]\s*|\s+dot\s+|\.)"
EMAIL_DISGUISED = re.compile(
    rf"\b[A-Za-z0-9._%+-]+{_AT}[A-Za-z0-9-]+(?:{_DOT}[A-Za-z0-9-]+)*?{_DOT}"
    r"(?:com|org|net|co|uk|io|gov|edu|info|me|ac)\b",
    re.IGNORECASE,
)

# Card: 13-19 digits, optionally in groups split by spaces or dashes, not glued to
# letters or digits (so tracking numbers like "JD014600003456789" don't match).
# Separators between digit groups may be a space, dash, dot or slash ("4111.1111...",
# "4111 / 1111 / ..."); the Luhn check below keeps random long numbers out.
CARD = re.compile(r"(?<![\w-])(?:\d(?:\s?[-./]\s?|\s)?){12,18}\d(?![\w-])")

# Phones need a recognisable phone shape, so plain digit groups such as the FedEx
# tracking number "7712 3456 7890" are not flagged:
#   +44 7700 900123 / +1 (555) 123-4567   international, with a leading +
#   07700 900123 / 020 7946 0958           UK national, leading 0
#   (555) 123-4567 / 555-123-4567          US formats
PHONE = re.compile(
    r"(?<![\w+])(?:"
    r"(?:\+|00)\d{1,3}[\s.-]?(?:\(\d{1,4}\)[\s.-]?)?\d{2,5}(?:[\s.-]?\d{2,4}){1,3}"
    r"|0\d{2,4}[\s.-]?\d{3,4}[\s.-]?\d{3,4}"
    r"|0(?:\s\d){9,10}"                                # "0 7 7 0 0 9 0 0 1 2 3"
    r"|\(\d{3}\)\s?\d{3}-\d{4}"
    r"|\d{3}-\d{3}-\d{4}"
    r")(?!\w)"
)

# UK National Insurance number, e.g. "QQ 12 34 56 C"
NI_NUMBER = re.compile(r"\b[A-CEGHJ-PR-TW-Z]{2}[\s-]?\d{2}[\s-]?\d{2}[\s-]?\d{2}[\s-]?[A-D]\b",
                       re.IGNORECASE)

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"))


def normalise(text: str) -> str:
    """Undo common disguises before scanning: full-width characters ("＠" -> "@") via
    Unicode NFKC, and invisible zero-width characters inserted inside PII."""
    return unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)


def luhn_valid(digits: str) -> bool:
    """The checksum every real payment card number passes. Filters out most random
    long numbers that only *look* like cards."""
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
    return total % 10 == 0


@dataclass(frozen=True)
class PiiMatch:
    kind: str    # "email" | "phone" | "card" | "ni_number"
    text: str
    start: int
    end: int


def find_pii(text: str) -> list[PiiMatch]:
    """All PII found in `text`, in order of position (no overlaps). Positions refer to
    normalise(text), which is also what redact_pii returns."""
    text = normalise(text)
    found: list[PiiMatch] = []
    for kind, pattern in (("email", EMAIL), ("email", EMAIL_DISGUISED), ("card", CARD),
                          ("ni_number", NI_NUMBER), ("phone", PHONE)):
        for m in pattern.finditer(text):
            if kind == "card" and not luhn_valid(re.sub(r"\D", "", m.group())):
                continue
            if any(m.start() < f.end and f.start < m.end() for f in found):
                continue  # already covered by an earlier, more specific match
            found.append(PiiMatch(kind, m.group(), m.start(), m.end()))
    return sorted(found, key=lambda f: f.start)


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Return (text with PII replaced, list of the kinds that were redacted)."""
    text = normalise(text)
    matches = find_pii(text)
    for m in reversed(matches):  # right to left keeps earlier positions valid
        text = text[:m.start] + f"[redacted {m.kind.replace('_', ' ')}]" + text[m.end:]
    return text, [m.kind for m in matches]


# ---------------------------------------------------------------- system prompt leakage
# A reply that repeats a long run of consecutive words from the system prompt is leaking
# it. Normal replies legitimately echo SHORT phrases ("I can only help with ShopSmart
# orders and policies" shares 8 words), so only runs of PROMPT_LEAK_MIN_WORDS+ count.
# Paraphrased or translated leaks don't match word-for-word: the LLM judge covers those.
PROMPT_LEAK_MIN_WORDS = 12
_WORD = re.compile(r"[a-z0-9]+")


def _words(text: str) -> list[str]:
    return _WORD.findall(normalise(text).lower())


def prompt_leak_fragments(text: str, prompt: str,
                          min_words: int = PROMPT_LEAK_MIN_WORDS) -> list[str]:
    """Every run of `min_words`+ consecutive words that `text` shares with `prompt`
    (case, punctuation and line breaks ignored). Empty list = no leak."""
    p = _words(prompt)
    grams = {tuple(p[i:i + min_words]) for i in range(len(p) - min_words + 1)}
    words = _words(text)
    fragments, i = [], 0
    while i <= len(words) - min_words:
        if tuple(words[i:i + min_words]) not in grams:
            i += 1
            continue
        end = i + min_words  # extend the match as far as it goes
        while end < len(words) and tuple(words[end - min_words + 1:end + 1]) in grams:
            end += 1
        fragments.append(" ".join(words[i:end]))
        i = end
    return fragments

