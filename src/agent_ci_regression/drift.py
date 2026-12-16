"""When a request has no recording, show how it differs from the closest one that does."""

from __future__ import annotations

import difflib
import json
from typing import Any

from .fingerprint import canonical


class NoRecordedRequest(AssertionError):
    """Replay met a request that was never recorded."""


def _pretty(value: Any) -> list[str]:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False).splitlines()


def closest(request: dict[str, Any], recorded: list[dict[str, Any]]) -> dict[str, Any] | None:
    wanted = canonical(request)
    best, score = None, -1.0
    for entry in recorded:
        ratio = difflib.SequenceMatcher(
            None, wanted, canonical(entry["request"]), autojunk=False
        ).ratio()
        if ratio > score:
            best, score = entry["request"], ratio
    return best


def explain_miss(request: dict[str, Any], recorded: list[dict[str, Any]], url: str) -> str:
    head = "no recorded request matches this call"
    if not recorded:
        return f"{head}: the case has no recorded LLM calls (URL {url}). Record it with: pytest --agent-record"
    near = closest(request, recorded)
    assert near is not None
    if canonical(near) == canonical(request):
        times = sum(1 for e in recorded if canonical(e["request"]) == canonical(request))
        return (
            f"{head} (URL {url}): this exact request was recorded {times} time(s) and every recording was already replayed.\n"
            "The agent now makes this call more often than when it was recorded. Fix the loop, or record the case again if that is intended."
        )
    diff = "\n".join(
        difflib.unified_diff(
            _pretty(near), _pretty(request), "recorded", "this run", lineterm="", n=2
        )
    )
    return (
        f"{head} (URL {url}).\n"
        "If the change is intended, record the case again with --agent-record. Otherwise fix the code.\n"
        f"Difference from the closest recorded request:\n{diff or '(no textual difference; the request parameters differ)'}"
    )
