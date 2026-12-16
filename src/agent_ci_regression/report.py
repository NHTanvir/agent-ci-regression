"""A Markdown summary for the GitHub Actions job page."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def render(cases: list[dict[str, Any]]) -> str:
    if not cases:
        return ""
    lines = [
        "## Agent regression cases",
        "",
        "| Case | Mode | LLM calls | Tokens | Tools | Assertions |",
        "|---|---|---|---|---|---|",
    ]
    for case in cases:
        checks = case["assertions"]
        failed = [label for label, ok in checks if not ok]
        verdict = f"{len(checks) - len(failed)}/{len(checks)} passed" if checks else "none"
        if failed:
            verdict += f" (failed: {', '.join(failed)})"
        tools = ", ".join(case["tools"]) or "-"
        lines.append(
            f"| `{case['name']}` | {case['mode']} | {case['llm_calls']} | {case['tokens']} | {tools} | {verdict} |"
        )
    return "\n".join(lines) + "\n"


def write_step_summary(cases: list[dict[str, Any]], path: str | None = None) -> bool:
    target = path or os.environ.get("GITHUB_STEP_SUMMARY")
    text = render(cases)
    if not target or not text:
        return False
    with Path(target).open("a", encoding="utf-8") as handle:
        handle.write(text)
    return True
