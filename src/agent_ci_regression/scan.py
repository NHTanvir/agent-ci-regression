"""Search recorded cases for anything that looks like a secret or personal data that got through."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .redact import Redactor


@dataclass(frozen=True)
class Leak:
    case: str
    file: str
    kind: str


def scan_cassettes(root: Path) -> list[Leak]:
    """Every case folder under `root`: report each secret pattern still present in its files."""
    redactor = Redactor()
    leaks: list[Leak] = []
    if not root.is_dir():
        return leaks
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and (p / "meta.json").is_file()):
        for name in ("llm.jsonl", "tools.jsonl", "meta.json"):
            path = folder / name
            if path.is_file():
                text = path.read_text(encoding="utf-8")
                leaks += [Leak(folder.name, name, kind) for kind in redactor.find_secrets(text)]
    return leaks
