from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.sample_agent import FakeProvider

pytest_plugins = ["pytester"]

TEST_FILE = """
import httpx
import agent_ci_regression as agent_ci

BASE = "{base}"

@agent_ci.tool
def lookup_order(order_id):
    return {{"order_id": order_id, "status": "delivered"}}

def ask(prompt):
    reply = httpx.post(BASE + "/v1/chat/completions", json={{"model": "fake-1", "messages": [{{"role": "user", "content": prompt}}], "temperature": 0}}, headers={{"Authorization": "Bearer sk-test-1234567890abcdefghij"}})
    lookup_order(42)
    return reply.json()["choices"][0]["message"]

def test_refund(agent_case):
    ask("refund order 42")
    agent_case.expect_tools(["lookup_order"])
    agent_case.expect_no_tool("delete_*")
    agent_case.max_llm_calls(1)
"""


def setup(pytester: pytest.Pytester, provider: FakeProvider) -> None:
    pytester.makepyfile(test_agent=TEST_FILE.format(base=provider.url))
    pytester.makeini("[pytest]\nagent_ci_dir = cases\n")


def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "CI",
        "GITHUB_ACTIONS",
        "BUILD_NUMBER",
        "GITLAB_CI",
        "BUILDKITE",
        "AGENT_CI_ALLOW_RECORD",
        "GITHUB_STEP_SUMMARY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_record_then_offline_replay_in_a_real_pytest_session(
    pytester: pytest.Pytester, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean_env(monkeypatch)
    setup(pytester, provider)
    first = pytester.runpytest_subprocess("--agent-record")
    first.assert_outcomes(passed=1)
    saved = pytester.path / "cases" / "test_agent__test_refund"
    assert sorted(p.name for p in saved.iterdir()) == ["llm.jsonl", "meta.json", "tools.jsonl"]
    assert len(provider.requests) == 1
    provider.stop()  # the real endpoint is gone; replay must pass anyway
    second = pytester.runpytest_subprocess()
    second.assert_outcomes(passed=1)
    second.stdout.fnmatch_lines(["*agent-ci: 1 case(s), 1 LLM call(s) replayed*"])


def test_failing_test_never_writes_a_cassette(
    pytester: pytest.Pytester, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean_env(monkeypatch)
    pytester.makepyfile(
        test_agent=TEST_FILE.format(base=provider.url).replace(
            'expect_no_tool("delete_*")', 'expect_no_tool("lookup_*")'
        )
    )
    pytester.makeini("[pytest]\nagent_ci_dir = cases\n")
    result = pytester.runpytest_subprocess("--agent-record")
    result.assert_outcomes(failed=1)
    assert not (pytester.path / "cases").exists()


def test_replay_without_recording_fails_with_hint(
    pytester: pytest.Pytester, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean_env(monkeypatch)
    setup(pytester, provider)
    result = pytester.runpytest_subprocess()
    result.assert_outcomes(errors=1)
    result.stdout.fnmatch_lines(
        ["*no recorded case in*record it once with: pytest --agent-record*"]
    )
    assert (
        result.stdout.str().count("no recorded case in") == 2
    )  # once in the error, once in the summary
    assert provider.requests == []


@pytest.mark.parametrize("variable", ["CI", "GITHUB_ACTIONS"])
def test_record_refused_in_ci(
    pytester: pytest.Pytester,
    provider: FakeProvider,
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
) -> None:
    clean_env(monkeypatch)
    monkeypatch.setenv(variable, "true")
    setup(pytester, provider)
    refused = pytester.runpytest_subprocess("--agent-record")
    assert refused.ret == 4
    refused.stderr.fnmatch_lines(["*--agent-record is refused in CI*"])
    assert provider.requests == []
    allowed = pytester.runpytest_subprocess("--agent-record", "--agent-record-in-ci")
    allowed.assert_outcomes(passed=1)


def test_ci_zero_or_false_does_not_count_as_ci(
    pytester: pytest.Pytester, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean_env(monkeypatch)
    monkeypatch.setenv("CI", "false")
    setup(pytester, provider)
    pytester.runpytest_subprocess("--agent-record").assert_outcomes(passed=1)


def test_github_step_summary_written(
    pytester: pytest.Pytester,
    provider: FakeProvider,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    clean_env(monkeypatch)
    setup(pytester, provider)
    pytester.runpytest_subprocess("--agent-record").assert_outcomes(passed=1)
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    pytester.runpytest_subprocess().assert_outcomes(passed=1)
    text = summary.read_text()
    assert (
        "## Agent regression cases" in text
        and "`test_agent__test_refund`" in text
        and "lookup_order" in text
        and "3/3 passed" in text
    )


def test_marker_names_the_case(
    pytester: pytest.Pytester, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean_env(monkeypatch)
    source = (
        TEST_FILE.format(base=provider.url)
        .replace(
            "def test_refund", '@pytest.mark.agent_case(name="refund flow/v2")\ndef test_refund'
        )
        .replace("import httpx", "import httpx\nimport pytest")
    )
    pytester.makepyfile(test_agent=source)
    pytester.makeini("[pytest]\nagent_ci_dir = cases\n")
    pytester.runpytest_subprocess("--agent-record").assert_outcomes(passed=1)
    assert (pytester.path / "cases" / "refund-flow-v2" / "meta.json").is_file()


def test_changed_prompt_fails_with_readable_diff_in_pytest(
    pytester: pytest.Pytester, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean_env(monkeypatch)
    setup(pytester, provider)
    pytester.runpytest_subprocess("--agent-record").assert_outcomes(passed=1)
    pytester.makepyfile(
        test_agent=TEST_FILE.format(base=provider.url).replace(
            'ask("refund order 42")', 'ask("refund order 43")'
        )
    )
    result = pytester.runpytest_subprocess()
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(
        [
            "*no recorded request matches this call*",
            '*-      "content": "refund order 42"*',
            '*+      "content": "refund order 43"*',
        ]
    )
    meta = json.loads(
        (pytester.path / "cases" / "test_agent__test_refund" / "meta.json").read_text()
    )
    assert meta["schema"] == 1
