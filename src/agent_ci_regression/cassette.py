"""A case on disk: llm.jsonl, tools.jsonl and meta.json, written atomically and versioned."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = 1


class CassetteError(Exception):
    """The case is missing or was written by a different schema."""


@dataclass
class Cassette:
    llm: list[dict[str, Any]] = field(default_factory=list)
    tools: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


def _read_lines(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def load(directory: Path) -> Cassette:
    if not (directory / "meta.json").is_file():
        raise CassetteError(
            f"no recorded case in {directory}; record it once with: pytest --agent-record"
        )
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    if meta.get("schema") != SCHEMA:
        raise CassetteError(
            f"{directory} uses schema {meta.get('schema')}; this version reads schema {SCHEMA}. Record it again."
        )
    return Cassette(
        _read_lines(directory / "llm.jsonl"), _read_lines(directory / "tools.jsonl"), meta
    )


def _dump(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def save(directory: Path, cassette: Cassette) -> None:
    """Write to a sibling folder first, then swap it in, so a crash never leaves half a case."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{directory.name}.", dir=directory.parent))
    try:
        meta = {
            "schema": SCHEMA,
            "recordedAt": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            **cassette.meta,
        }
        meta["schema"] = SCHEMA
        (temp / "llm.jsonl").write_text(_dump(cassette.llm), encoding="utf-8")
        (temp / "tools.jsonl").write_text(_dump(cassette.tools), encoding="utf-8")
        (temp / "meta.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        old_meta = {}
        if (directory / "meta.json").is_file():
            old_meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
            if "failToPass" in old_meta and "failToPass" not in cassette.meta:
                meta["failToPass"] = old_meta["failToPass"]
                (temp / "meta.json").write_text(
                    json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
        if directory.exists():
            shutil.rmtree(directory)
        os.replace(temp, directory)
    finally:
        shutil.rmtree(temp, ignore_errors=True)
