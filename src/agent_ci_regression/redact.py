"""Remove secrets and personal data before anything is written. If redaction fails, nothing is written."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

#: Headers that are always dropped, never stored even in redacted form.
DROP_HEADERS = frozenset(
    {
        "authorization",
        "x-api-key",
        "api-key",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "openai-organization",
        "anthropic-organization-id",
    }
)
PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("anthropic-key", re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}")),
    ("openai-key", re.compile(r"sk-(?!ant-)(?:proj-|svcacct-)?[A-Za-z0-9_-]{16,}")),
    ("aws-key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github-token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("slack-token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b")),
    ("google-key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{16,}")),
    (
        "private-key",
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
    ),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
)
CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")


class RedactionError(Exception):
    """Redaction failed. The recording is abandoned and nothing is written."""


def luhn(digits: str) -> bool:
    total, flip = 0, False
    for char in reversed(digits):
        number = int(char)
        if flip:
            number = number * 2 - 9 if number * 2 > 9 else number * 2
        total += number
        flip = not flip
    return total % 10 == 0


def _cards(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        return "[REDACTED:card]" if 13 <= len(digits) <= 19 and luhn(digits) else match.group(0)

    return CARD.sub(replace, text)


def redact_text(text: str) -> str:
    for kind, pattern in PATTERNS:
        text = pattern.sub(f"[REDACTED:{kind}]", text)
    return _cards(text)


def redact(value: Any) -> Any:
    """Redact every string in a JSON-like value. Keys are kept, values are cleaned."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


def clean_headers(
    headers: dict[str, str], keep: tuple[str, ...] = ("content-type",)
) -> dict[str, str]:
    """Only a short allow-list of response headers is kept; the drop list is never stored."""
    return {
        k.lower(): redact_text(v)
        for k, v in headers.items()
        if k.lower() in keep and k.lower() not in DROP_HEADERS
    }


class Redactor:
    """Wraps the redaction functions so a failure aborts the recording instead of leaking data."""

    def __init__(self, func: Callable[[Any], Any] = redact) -> None:
        self._func = func

    def __call__(self, value: Any) -> Any:
        try:
            return self._func(value)
        except Exception as exc:
            raise RedactionError(
                f"redaction failed ({type(exc).__name__}: {exc}); nothing was written"
            ) from exc

    def find_secrets(self, text: str) -> list[str]:
        """Names of the patterns that still match, for the cassette scanner."""
        found = [kind for kind, pattern in PATTERNS if pattern.search(text)]
        if any(
            luhn(re.sub(r"\D", "", m.group(0)))
            for m in CARD.finditer(text)
            if 13 <= len(re.sub(r"\D", "", m.group(0))) <= 19
        ):
            found.append("card")
        return found
