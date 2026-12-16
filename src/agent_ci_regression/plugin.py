"""The pytest plugin: an `agent_case` fixture, `--agent-record` and fail-closed defaults."""

from __future__ import annotations

import os
import re
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Any

import pytest

from .case import AgentCase
from .cassette import CassetteError
from .report import write_step_summary

CI_VARS = ("CI", "GITHUB_ACTIONS", "BUILD_NUMBER", "GITLAB_CI", "BUILDKITE")


def running_in_ci() -> bool:
    return any(os.environ.get(v, "").lower() not in ("", "0", "false") for v in CI_VARS)


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("agent-ci", "agent-ci-regression")
    group.addoption(
        "--agent-record",
        action="store_true",
        default=False,
        help="record agent cases with real calls instead of replaying them",
    )
    group.addoption(
        "--agent-record-in-ci",
        action="store_true",
        default=False,
        help="allow --agent-record when a CI environment is detected",
    )
    parser.addini(
        "agent_ci_dir",
        "folder for recorded cases, relative to the rootdir",
        default="tests/agent_cases",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "agent_case(name=None): name the recorded case instead of using the test name"
    )
    config._agent_ci_cases = []  # type: ignore[attr-defined]
    allowed = (
        config.getoption("--agent-record-in-ci") or os.environ.get("AGENT_CI_ALLOW_RECORD") == "1"
    )
    if config.getoption("--agent-record") and running_in_ci() and not allowed:
        raise pytest.UsageError(
            "--agent-record is refused in CI because it would spend real API calls. Record locally, commit the cases, "
            "or pass --agent-record-in-ci (or set AGENT_CI_ALLOW_RECORD=1) if you mean it."
        )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[Any, Any, None]:
    outcome: Any = yield
    setattr(item, f"agent_rep_{call.when}", outcome.get_result())


def case_name(item: pytest.Item) -> str:
    marker = item.get_closest_marker("agent_case")
    if marker is not None and marker.kwargs.get("name"):
        raw = str(marker.kwargs["name"])
    else:
        raw = f"{Path(str(item.path)).stem}__{item.name}"
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", raw).strip("-")


@pytest.fixture
def agent_case(request: pytest.FixtureRequest) -> Iterator[AgentCase]:
    config = request.config
    from .transport import BACKENDS

    if not BACKENDS:
        pytest.fail(
            "agent-ci-regression needs httpx (or httpx2): pip install 'agent-ci-regression[pytest]'",
            pytrace=False,
        )
    mode = "record" if config.getoption("--agent-record") else "replay"
    name = case_name(request.node)
    directory = Path(str(config.rootpath)) / str(config.getini("agent_ci_dir")) / name
    problem = ""
    try:
        case = AgentCase(name, directory, mode)
    except CassetteError as exc:
        problem = str(exc)
    if problem:
        pytest.fail(problem, pytrace=False)
    with case.activate():
        yield case
    config._agent_ci_cases.append(case.summary())  # type: ignore[attr-defined]
    report: Any = getattr(request.node, "agent_rep_call", None)
    if mode == "record" and report is not None and report.passed:
        case.commit()


def pytest_sessionfinish(session: pytest.Session) -> None:
    write_step_summary(getattr(session.config, "_agent_ci_cases", []))


def pytest_terminal_summary(terminalreporter: Any, config: pytest.Config) -> None:
    cases = getattr(config, "_agent_ci_cases", [])
    if cases:
        calls = sum(c["llm_calls"] for c in cases)
        terminalreporter.write_line(
            f"agent-ci: {len(cases)} case(s), {calls} LLM call(s) {cases[0]['mode']}ed"
        )
