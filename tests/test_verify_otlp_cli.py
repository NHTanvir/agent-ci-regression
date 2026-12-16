from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from agent_ci_regression import cassette
from agent_ci_regression.cli import main
from agent_ci_regression.otlp import OtlpError, attributes, build_case, import_trace, value_of
from agent_ci_regression.verify import VerifyError, verify

APP_FIXED = (
    "def answer(order):\n    return 'refund' if order['status'] == 'delivered' else 'wait'\n"
)
APP_BROKEN = "def answer(order):\n    return 'wait'\n"
CASE_TEST = "from app import answer\n\n\ndef test_refund_delivered():\n    assert answer({'status': 'delivered'}) == 'refund'\n"


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.email=t@example.com", "-c", "user.name=t", *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    (root / "app.py").write_text(APP_BROKEN)
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "broken")
    (root / "app.py").write_text(APP_FIXED)
    (root / "tests").mkdir()
    (root / "tests" / "test_case.py").write_text(CASE_TEST)
    (root / "tests" / "agent_cases").mkdir()
    (root / "tests" / "agent_cases" / ".keep").write_text("")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "fix and add case")
    return root


def test_verify_fail_to_pass_holds(repo: Path) -> None:
    result = verify(repo, "HEAD~1", ["tests/test_case.py::test_refund_delivered"])
    assert result.ok, result.message
    assert result.base_code != 0 and result.head_code == 0
    assert "fail-to-pass holds" in result.message
    assert git(repo, "worktree", "list").count("\n") == 0, "worktree must be removed"
    assert git(repo, "status", "--porcelain") == ""


def test_verify_rejects_case_that_passes_on_base(repo: Path) -> None:
    (repo / "tests" / "test_case.py").write_text("def test_refund_delivered():\n    assert True\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "weak case")
    result = verify(repo, "HEAD~1", ["tests/test_case.py::test_refund_delivered"])
    assert not result.ok and "PASSES on the base commit" in result.message


def test_verify_rejects_case_failing_on_head(repo: Path) -> None:
    (repo / "app.py").write_text(APP_BROKEN)
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "regress again")
    result = verify(repo, "HEAD~2", ["tests/test_case.py::test_refund_delivered"])
    assert not result.ok and "FAILS on HEAD" in result.message


def test_verify_errors_are_clear(repo: Path, tmp_path: Path) -> None:
    with pytest.raises(VerifyError, match="git rev-parse failed"):
        verify(repo, "no-such-ref", ["tests/test_case.py"])
    with pytest.raises(VerifyError):
        verify(tmp_path, "HEAD", ["tests/test_case.py"])
    with pytest.raises(VerifyError, match="was not found"):
        verify(repo, "HEAD~1", ["tests/missing.py::test_x"])
    assert git(repo, "worktree", "list").count("\n") == 0


def test_cli_verify_writes_meta_and_exit_codes(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case = repo / "tests" / "agent_cases" / "refund"
    case.mkdir()
    (case / "meta.json").write_text(json.dumps({"schema": 1}))
    args = [
        "verify",
        "tests/test_case.py::test_refund_delivered",
        "--base",
        "HEAD~1",
        "--repo",
        str(repo),
        "--case",
        "refund",
        "--write",
    ]
    assert main(args) == 0
    assert json.loads((case / "meta.json").read_text())["failToPass"]["verified"] is True
    assert "fail-to-pass holds" in capsys.readouterr().out
    assert main(["verify", "tests/test_case.py", "--base", "nope", "--repo", str(repo)]) == 2
    assert "error:" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exit_info:
        main([])
    assert exit_info.value.code == 2


def span(
    trace: str,
    name: str,
    start: int,
    attrs: dict[str, Any],
    events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    def wrap(v: Any) -> dict[str, Any]:
        if isinstance(v, bool):
            return {"boolValue": v}
        if isinstance(v, int):
            return {"intValue": str(v)}
        return {"stringValue": v}

    return {
        "traceId": trace,
        "spanId": name,
        "name": name,
        "startTimeUnixNano": str(start),
        "attributes": [{"key": k, "value": wrap(v)} for k, v in attrs.items()],
        "events": events or [],
    }


def event(name: str, **attrs: str) -> dict[str, Any]:
    return {
        "name": name,
        "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in attrs.items()],
    }


def otlp_document(trace: str = "abc123") -> dict[str, Any]:
    spans = [
        span(
            trace,
            "chat",
            2,
            {
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": "openai",
                "gen_ai.request.model": "gpt-x",
                "gen_ai.usage.input_tokens": 30,
                "gen_ai.usage.output_tokens": 8,
            },
            [
                event("gen_ai.user.message", content="refund order 42 for ana@example.com"),
                event(
                    "gen_ai.choice", message=json.dumps({"role": "assistant", "content": "done"})
                ),
            ],
        ),
        span(
            trace,
            "tool",
            3,
            {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "refund",
                "gen_ai.tool.call.arguments": json.dumps({"order_id": 42}),
                "gen_ai.tool.call.result": json.dumps({"ok": True}),
            },
        ),
        span("other", "chat", 1, {"gen_ai.request.model": "zzz"}),
    ]
    return {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}


def test_otlp_value_decoding() -> None:
    assert value_of({"intValue": "5"}) == 5 and value_of(
        {"arrayValue": {"values": [{"stringValue": "a"}]}}
    ) == ["a"]
    assert (
        attributes([{"key": "k", "value": {"boolValue": True}}]) == {"k": True}
        and attributes(None) == {}
    )
    assert value_of({"kvlistValue": {"values": [{"key": "x", "value": {"doubleValue": 1.5}}]}}) == {
        "x": 1.5
    }


def test_otlp_builds_case_with_redaction_and_usage() -> None:
    case, tools = build_case(otlp_document(), "abc123")
    assert tools == ["refund"] and len(case.llm) == 1 and len(case.tools) == 1
    entry = case.llm[0]
    assert (
        entry["provider"] == "openai-chat"
        and entry["usage"] == {"input": 30, "output": 8}
        and entry["imported"] is True
    )
    assert "ana@example.com" not in json.dumps(entry) and "[REDACTED:email]" in json.dumps(entry)
    assert case.tools[0]["args"] == {"order_id": 42} and case.tools[0]["result"] == {"ok": True}
    assert "note" in case.meta["imported"]
    with pytest.raises(OtlpError, match="was not found"):
        build_case(otlp_document(), "missing")
    with pytest.raises(OtlpError, match="no gen_ai spans"):
        build_case(
            {
                "resourceSpans": [
                    {"scopeSpans": [{"spans": [span("t", "http", 1, {"http.method": "GET"})]}]}
                ]
            },
            "t",
        )


def test_otlp_import_writes_loadable_case_and_stub(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "trace.json"
    source.write_text(json.dumps(otlp_document()))
    target, stub = import_trace(
        source, "abc123", "from-prod", tmp_path / "cases", tmp_path / "tests"
    )
    loaded = cassette.load(target)
    assert loaded.llm[0]["request"]["model"] == "gpt-x"
    assert (
        stub is not None
        and 'expect_tools(["refund"])' in stub.read_text()
        and "def test_from_prod(agent_case)" in stub.read_text()
    )
    compile(stub.read_text(), str(stub), "exec")
    assert (
        main(
            [
                "import-otlp",
                str(source),
                "--trace-id",
                "nope",
                "--name",
                "x",
                "--cases-dir",
                str(tmp_path / "c2"),
            ]
        )
        == 2
    )
    assert "was not found" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert main(["import-otlp", str(bad), "--trace-id", "t", "--name", "x"]) == 2
    assert (
        main(
            [
                "import-otlp",
                str(source),
                "--trace-id",
                "abc123",
                "--name",
                "ok",
                "--cases-dir",
                str(tmp_path / "c3"),
            ]
        )
        == 0
    )


def test_cli_check_cassettes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    case = tmp_path / "cases" / "a"
    case.mkdir(parents=True)
    (case / "meta.json").write_text('{"schema": 1}')
    (case / "llm.jsonl").write_text('{"x": "fine"}\n')
    assert main(["check-cassettes", str(tmp_path / "cases")]) == 0
    (case / "tools.jsonl").write_text('{"result": "AK\x49AABCDEFGHIJKLMNOP"}\n')
    assert main(["check-cassettes", str(tmp_path / "cases")]) == 1
    out = capsys.readouterr().out
    assert "a/tools.jsonl: looks like a aws-key" in out and "1 problem(s)" in out


def test_check_cassettes_missing_folder_fails_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["check-cassettes", str(tmp_path / "typo")]) == 2
    assert "nothing was checked" in capsys.readouterr().err
