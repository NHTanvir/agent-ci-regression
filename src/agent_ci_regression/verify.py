"""Fail-to-pass: a case must fail on the base commit and pass on HEAD, or it proves nothing."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


class VerifyError(Exception):
    """The check could not run (not a git repository, unknown base)."""


@dataclass
class Result:
    ok: bool
    base_sha: str
    base_code: int
    head_code: int
    message: str


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if done.returncode != 0:
        raise VerifyError(
            f"git {args[0]} failed: {done.stderr.strip().splitlines()[-1] if done.stderr.strip() else 'unknown error'}"
        )
    return done.stdout.strip()


def _pytest(folder: Path, selectors: list[str], extra: list[str]) -> tuple[int, str]:
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-x",
        "-p",
        "no:cacheprovider",
        *extra,
        *selectors,
    ]
    done = subprocess.run(
        command,
        cwd=folder,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    return done.returncode, (done.stdout + done.stderr)[-2000:]


def _overlay(repo: Path, worktree: Path, selectors: list[str], cases_dir: str) -> None:
    """Put the case's tests and recordings from the working tree on top of the base commit's code."""
    wanted = {s.split("::")[0] for s in selectors} | {cases_dir}
    for relative in wanted:
        source, target = repo / relative, worktree / relative
        if source.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(source, target)
        elif source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        else:
            raise VerifyError(f"{relative} was not found in {repo}")


def verify(
    repo: Path,
    base: str,
    selectors: list[str],
    cases_dir: str = "tests/agent_cases",
    pytest_args: list[str] | None = None,
) -> Result:
    root = Path(_git(repo, "rev-parse", "--show-toplevel"))
    base_sha = _git(root, "rev-parse", "--verify", f"{base}^{{commit}}")
    scratch = Path(tempfile.mkdtemp(prefix="agent-ci-verify-"))
    worktree = scratch / "base"
    added = False
    try:
        _git(root, "worktree", "add", "--detach", str(worktree), base_sha)
        added = True
        _overlay(root, worktree, selectors, cases_dir)
        base_code, base_out = _pytest(worktree, selectors, pytest_args or [])
        head_code, head_out = _pytest(root, selectors, pytest_args or [])
    finally:
        if added:
            subprocess.run(
                ["git", "-C", str(root), "worktree", "remove", "--force", str(worktree)],
                capture_output=True,
            )
        shutil.rmtree(scratch, ignore_errors=True)
        subprocess.run(["git", "-C", str(root), "worktree", "prune"], capture_output=True)
    if base_code == 0:
        return Result(
            False,
            base_sha,
            base_code,
            head_code,
            f"the case PASSES on the base commit {base_sha[:7]}, so it does not catch the bug it was written for.\n{base_out}",
        )
    if head_code != 0:
        return Result(
            False,
            base_sha,
            base_code,
            head_code,
            f"the case FAILS on HEAD; the fix does not satisfy it.\n{head_out}",
        )
    return Result(
        True,
        base_sha,
        base_code,
        head_code,
        f"fail-to-pass holds: fails on {base_sha[:7]}, passes on HEAD",
    )


def mark_verified(root: Path, cases_dir: str, case: str, base_sha: str) -> None:
    meta_path = root / cases_dir / case / "meta.json"
    if not meta_path.is_file():
        raise VerifyError(f"{meta_path} was not found")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["failToPass"] = {"base": base_sha, "verified": True}
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
